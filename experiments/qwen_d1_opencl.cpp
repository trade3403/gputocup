#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#include <string>
#include <memory>
#include <iomanip>
#include "d1_opencl_resident.hpp"
#include <iostream>
#ifdef GPUCPU_NATIVE_ONLY
#include "../native/fp32_parallel.hpp"
#ifdef GPUCPU_COMPARE_OPENBLAS
#include "../native/fp32_compare_openblas.hpp"
#endif
namespace cpu_native {
enum class Backend { strict, openblas };
inline void configure_blas_threads(int) { (void)native_fp32_pool(); }
inline void backend_matmul(MatmulShape s,const float* a,const float* w,float* c,Backend backend){
#ifdef GPUCPU_COMPARE_OPENBLAS
    if(backend==Backend::openblas){comparison_blas().matmul(s,a,w,c);return;}
#else
    if(backend!=Backend::strict)throw std::invalid_argument("OpenBLAS comparison not compiled");
#endif
    parallel_strict_fp32(s,a,w,c);
}
}
#else
#include "../native/fp32_backend.hpp"
#endif
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>
using namespace cpu_native;
using V=std::vector<float>;
constexpr size_t D=896,H=14,K=2,A=64,F=4864,L=24;
V read(const std::string& n,size_t count){V x(count);std::ifstream f("results/qwen/"+n+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(x.data()),count*4)||f.peek()!=EOF)throw std::runtime_error(n);return x;}
// Explicitly selected by the standalone native model entry point only.
static bool use_packed16=false;
static std::unique_ptr<D1OpenCLResident> gpu_engine;
static bool gpu_small_cpu=false;
#ifdef GPUCPU_V95_FMA
static bool v95_fuse(){
    static const bool enabled=[]{
        const char* p=std::getenv("GPUCPU_V95_FUSE");std::string s=p?p:"0";
        if(s!="0"&&s!="1")throw std::invalid_argument("V95 fusion flag");
        return s=="1";
    }();
    return use_packed16&&enabled;
}
static void append_projection(V& first,V& next){
    first.insert(first.end(),next.begin(),next.end());V().swap(next);
}
static void v95_log(){
    std::cout<<"V95_KERNEL="<<v95_kernel_name()<<" V95_FUSE="<<v95_fuse()<<" V95_AVX2_FMA="<<v95_fma_available()<<std::endl;
}
#endif
V read_matrix(const std::string& name,size_t n,size_t k){
    V x=read(name,n*k);
#if defined(GPUCPU_NATIVE_ONLY) && defined(GPUCPU_RUNTIME_SIMD)
    if(use_packed16)pack16_inplace(x,n,k);
#endif
    return x;
}
V mm(const V& x,const V& w,size_t t,size_t k,size_t n,Backend b){
    V y(t*n);
    if(gpu_engine&&(!gpu_small_cpu||t>1||n>=1024)){gpu_engine->matmul(x.data(),w.data(),y.data(),t,k,n);return y;}
#if defined(GPUCPU_NATIVE_ONLY) && defined(GPUCPU_RUNTIME_SIMD)
    if(use_packed16){native_fp32_pool().run({t,n,k},x.data(),w.data(),y.data(),true);return y;}
#endif
    backend_matmul({t,n,k},x.data(),w.data(),y.data(),b);return y;
}
void copy_embedding(const V& emb,size_t id,float* out){
#if defined(GPUCPU_NATIVE_ONLY) && defined(GPUCPU_RUNTIME_SIMD)
    if(use_packed16){packed16_read_row(emb.data(),D,id,out);return;}
#endif
    std::copy_n(emb.data()+id*D,D,out);
}
V rms(const V& x,const V& w,double eps){V y(x.size());for(size_t i=0;i<x.size();i+=D){double ss=0;for(size_t j=0;j<D;++j)ss+=double(x[i+j])*x[i+j];float a=1/std::sqrt(ss/D+eps);for(size_t j=0;j<D;++j)y[i+j]=x[i+j]*a*w[j];}return y;}
struct Layer{V in,post,q,k,v,o,qb,kb,vb,g,u,down;Layer(size_t i,bool load_ffn=true){auto p="model.layers."+std::to_string(i)+".";in=read(p+"input_layernorm.weight",D);post=read(p+"post_attention_layernorm.weight",D);q=read_matrix(p+"self_attn.q_proj.weight",D,D);k=read_matrix(p+"self_attn.k_proj.weight",K*A,D);v=read_matrix(p+"self_attn.v_proj.weight",K*A,D);o=read_matrix(p+"self_attn.o_proj.weight",D,D);qb=read(p+"self_attn.q_proj.bias",D);kb=read(p+"self_attn.k_proj.bias",K*A);vb=read(p+"self_attn.v_proj.bias",K*A);if(load_ffn){g=read_matrix(p+"mlp.gate_proj.weight",F,D);u=read_matrix(p+"mlp.up_proj.weight",F,D);down=read_matrix(p+"mlp.down_proj.weight",D,F);}
#ifdef GPUCPU_V95_FMA
if(v95_fuse()){
    // Concatenating whole packed16 blocks preserves layout and precision;
    // no permanent duplicate model weights. Temporary vector growth at load.
    q.reserve((D+2*K*A)*D);append_projection(q,k);append_projection(q,v);
    if(load_ffn){g.reserve(2*F*D);append_projection(g,u);}
}
#endif
}};

void bias(V& x,const V& b){for(size_t i=0;i<x.size();++i)x[i]+=b[i%b.size()];}
void rope(V& x,size_t t,size_t heads,double theta,size_t offset){for(size_t i=0;i<t;++i)for(size_t h=0;h<heads;++h)for(size_t j=0;j<A/2;++j){double a=(i+offset)/std::pow(theta,double(2*j)/A);float c=std::cos(a),s=std::sin(a);size_t z=(i*heads+h)*A+j;float u=x[z],v=x[z+A/2];x[z]=u*c-v*s;x[z+A/2]=v*c+u*s;}}
struct Cache{V k,v;};
V attention_block(V x,const Layer& l,size_t t,double theta,double eps,Backend b,Cache& cache){auto n=rms(x,l.in,eps);V q,k,v;
#ifdef GPUCPU_V95_FMA
if(v95_fuse()){
    auto joined=mm(n,l.q,t,D,D+2*K*A,b);q.resize(t*D);k.resize(t*K*A);v.resize(t*K*A);
    for(size_t r=0;r<t;++r){
        auto p=joined.data()+r*(D+2*K*A);
        std::copy_n(p,D,q.data()+r*D);std::copy_n(p+D,K*A,k.data()+r*K*A);std::copy_n(p+D+K*A,K*A,v.data()+r*K*A);
    }
}else
#endif
{q=mm(n,l.q,t,D,D,b);k=mm(n,l.k,t,D,K*A,b);v=mm(n,l.v,t,D,K*A,b);}
bias(q,l.qb);bias(k,l.kb);bias(v,l.vb);size_t old=cache.k.size()/(K*A);rope(q,t,H,theta,old);rope(k,t,K,theta,old);cache.k.insert(cache.k.end(),k.begin(),k.end());cache.v.insert(cache.v.end(),v.begin(),v.end());V ctx(t*D),score(old+t);for(size_t i=0;i<t;++i)for(size_t h=0;h<H;++h){size_t kh=h/(H/K);float mx=-INFINITY;for(size_t j=0;j<=old+i;++j){float a=0;for(size_t z=0;z<A;++z)a+=q[(i*H+h)*A+z]*cache.k[(j*K+kh)*A+z];score[j]=a/8;mx=std::max(mx,score[j]);}double sum=0;for(size_t j=0;j<=old+i;++j){score[j]=std::exp(score[j]-mx);sum+=score[j];}for(size_t z=0;z<A;++z){float a=0;for(size_t j=0;j<=old+i;++j)a+=float(score[j]/sum)*cache.v[(j*K+kh)*A+z];ctx[(i*H+h)*A+z]=a;}}auto y=mm(ctx,l.o,t,D,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];return x;}
V block(V x,const Layer& l,size_t t,double theta,double eps,Backend b,Cache& cache){x=attention_block(std::move(x),l,t,theta,eps,b,cache);auto n=rms(x,l.post,eps);V g;
#ifdef GPUCPU_V95_FMA
if(v95_fuse()){
    auto joined=mm(n,l.g,t,D,2*F,b);g.resize(t*F);
    for(size_t r=0;r<t;++r)for(size_t i=0;i<F;++i){
        float gate=joined[r*2*F+i];g[r*F+i]=gate/(1+std::exp(-gate))*joined[r*2*F+F+i];
    }
}else
#endif
{g=mm(n,l.g,t,D,F,b);auto u=mm(n,l.u,t,D,F,b);for(size_t i=0;i<g.size();++i)g[i]=g[i]/(1+std::exp(-g[i]))*u[i];}
auto y=mm(g,l.down,t,F,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];return x;}


int main(int argc,char**argv){try{
 if(argc!=2)return 2;std::string mode=argv[1];
 if(mode!="native"&&mode!="blas"&&mode!="opencl"&&mode!="hybrid")return 2;
 std::cout<<std::setprecision(10)<<std::unitbuf;
 use_packed16=mode=="native";gpu_small_cpu=mode=="hybrid";
 if(mode=="native"&&runtime_isa()==RuntimeIsa::legacy)throw std::runtime_error("native SIMD unavailable");
 if(mode=="blas"||mode=="hybrid")comparison_blas().configure(int(configured_fp32_threads()));
 else configure_blas_threads(1);
 if(mode=="opencl"||mode=="hybrid")gpu_engine=std::make_unique<D1OpenCLResident>();
 auto backend=mode=="blas"||mode=="hybrid"?Backend::openblas:Backend::strict;
 size_t vocab;double theta,eps;std::ifstream cfg("results/qwen/config.txt");if(!(cfg>>vocab>>theta>>eps)||vocab!=151936)throw std::runtime_error("config");
 auto load_start=std::chrono::steady_clock::now();
 std::vector<Layer> layers;layers.reserve(L);for(size_t i=0;i<L;++i)layers.emplace_back(i);
 auto emb=read_matrix("model.embed_tokens.weight",vocab,D),norm=read("model.norm.weight",D);
 std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;while(f>>id){if(id<0||size_t(id)>=vocab)throw std::runtime_error("token range");ids.push_back(id);}
 if(ids.size()<=5||ids.size()>64)throw std::runtime_error("token fixture");
 size_t prompt=ids.size()-5;std::vector<V> refs;for(int i=0;i<5;i++)refs.emplace_back(read("ref"+std::to_string(i),vocab));
 std::cout<<"D1_MODEL_LOAD_SECONDS="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-load_start).count()<<" mode="<<mode<<" threads="<<configured_fp32_threads()<<"\n";
 std::vector<double> rates,prefills;double maxerr=0;
 for(int trial=0;trial<4;trial++){
  std::vector<Cache> caches(L);double total=0,prefill=0,trialerr=0;uint64_t before=gpu_engine?gpu_engine->weight_uploads:0;
  for(uint32_t step=0;step<5;++step){
   size_t t=step?1:prompt,offset=step?prompt+step-1:0;
   auto start=std::chrono::steady_clock::now();V x(t*D);
   for(size_t i=0;i<t;++i)copy_embedding(emb,size_t(ids[offset+i]),x.data()+i*D);
   for(size_t i=0;i<L;++i)x=block(std::move(x),layers[i],t,theta,eps,backend,caches[i]);
   V last(x.end()-D,x.end());last=rms(last,norm,eps);auto y=mm(last,emb,1,D,vocab,backend);
   double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
   if(step)total+=sec;else prefill=sec;
   double error=0;for(size_t i=0;i<vocab;++i){double e=std::abs(double(y[i])-refs[step][i]);if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite logits");error=std::max(error,e);}
   int token=int(std::max_element(y.begin(),y.end())-y.begin());
   std::cout<<"D1_MODEL_STEP mode="<<mode<<" trial="<<trial<<" step="<<step<<" seconds="<<sec<<" max_abs="<<error<<" token="<<token<<" expected="<<ids[prompt+step]<<"\n";
   if(error>0.001||token!=ids[prompt+step])throw std::runtime_error("FP32 full logits or token mismatch");
   trialerr=std::max(trialerr,error);
  }
  if(trial&&gpu_engine&&gpu_engine->weight_uploads!=before)throw std::runtime_error("weight upload in measured trial");
  if(trial){rates.push_back(4/total);prefills.push_back(prefill);}
  maxerr=std::max(maxerr,trialerr);
  std::cout<<"D1_MODEL_TRIAL mode="<<mode<<" trial="<<trial<<" matched_tokens=5 decode_tok_s="<<4/total<<" prefill_s="<<prefill<<" max_abs="<<trialerr<<"\n";
 }
 std::sort(rates.begin(),rates.end());std::sort(prefills.begin(),prefills.end());
 if(gpu_engine)gpu_engine->report();
 PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1_MODEL_PEAK_RSS_BYTES="<<pm.PeakWorkingSetSize<<"\n";
 std::cout<<"D1_MODEL_PASS mode="<<mode<<" matched_tokens=5 max_abs="<<maxerr<<" median_decode_tok_s="<<rates[1]<<" median_prefill_s="<<prefills[1]<<" trials="<<rates[0]<<","<<rates[1]<<","<<rates[2]<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<"D1_MODEL_ERROR "<<e.what()<<"\n";return 1;}}
