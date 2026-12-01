// Native pure-GPU Qwen2.5-0.5B forward; GPU tensor ops, CPU I/O and validation only.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#include "d1_cuda_full.hpp"
#include "d1_extended_bench.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <array>
#include <algorithm>
using P=uint64_t;using V=std::vector<float>;constexpr int D=896,F=4864,L=24,VOCAB=151936,MAX=2048;
V read(const std::string& n,size_t count){V x(count);std::ifstream f("results/qwen/"+n+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(x.data()),count*4)||f.peek()!=EOF)throw std::runtime_error(n);return x;}
template<class F0>double sec(F0 f){auto a=std::chrono::steady_clock::now();f();return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();}
struct Layer{P in,post,q,k,v,o,qb,kb,vb,g,u,down,K,V;};
struct Model{
 D1CudaFull gpu;std::vector<Layer> layers;P emb{},norm{},angles{},ids{},x{},n{},q{},k{},v{},att{},tmp{},g{},u{},logits{};float eps{};
 void* kg{},*kr{},*kb{},*ks{},*ka{},*kd{},*kf{};
 P load(const std::string& name,size_t count){auto a=read(name,count);P p=gpu.device_alloc(count*4);gpu.upload(p,a.data(),count*4);return p;}
 P buf(size_t count){return gpu.device_alloc(count*4);}
 template<class... T>void launch(void* f,unsigned blocks,unsigned threads,T... args){void* ptrs[]={static_cast<void*>(&args)...};gpu.kernel(f,blocks,threads,ptrs);}
 Model(const char* cubin,double theta,double e):eps(float(e)){
  gpu.load_module(cubin);kg=gpu.function("gather");kr=gpu.function("rms");kb=gpu.function("bias_rope");ks=gpu.function("kv_store");ka=gpu.function("attention");kd=gpu.function("add");kf=gpu.function("swiglu");
  emb=load("model.embed_tokens.weight",size_t(VOCAB)*D);norm=load("model.norm.weight",D);
  for(int i=0;i<L;i++){auto p="model.layers."+std::to_string(i)+".";Layer l{};
   l.in=load(p+"input_layernorm.weight",D);l.post=load(p+"post_attention_layernorm.weight",D);l.q=load(p+"self_attn.q_proj.weight",D*D);l.k=load(p+"self_attn.k_proj.weight",128*D);l.v=load(p+"self_attn.v_proj.weight",128*D);l.o=load(p+"self_attn.o_proj.weight",D*D);
   l.qb=load(p+"self_attn.q_proj.bias",D);l.kb=load(p+"self_attn.k_proj.bias",128);l.vb=load(p+"self_attn.v_proj.bias",128);
   l.g=load(p+"mlp.gate_proj.weight",F*D);l.u=load(p+"mlp.up_proj.weight",F*D);l.down=load(p+"mlp.down_proj.weight",D*F);l.K=buf(MAX*128);l.V=buf(MAX*128);layers.push_back(l);
  }
  // RoPE constant lookup generated once, not per-token CPU model computation.
  V a(MAX*64);for(int r=0;r<MAX;r++)for(int j=0;j<32;j++){double z=r/std::pow(theta,double(2*j)/64);a[r*64+j]=float(std::cos(z));a[r*64+j+32]=float(std::sin(z));}
  angles=buf(a.size());gpu.upload(angles,a.data(),a.size()*4);
  ids=buf(MAX);x=buf(MAX*D);n=buf(MAX*D);q=buf(MAX*D);k=buf(MAX*128);v=buf(MAX*128);att=buf(MAX*D);tmp=buf(MAX*D);g=buf(MAX*F);u=buf(MAX*F);logits=buf(VOCAB);
  gpu.synchronize();
 }
 V forward(const int* tokens,int t,int pos){
  if(t<1||pos<0||pos+t>MAX)throw std::runtime_error("context");
  gpu.upload(ids,tokens,t*sizeof(int));launch(kg,(t*D+127)/128,128,emb,ids,x,t);
  for(auto l:layers){
   launch(kr,t,128,x,l.in,n,t,eps);gpu.project(l.q,n,q,t,D,D);gpu.project(l.k,n,k,t,D,128);gpu.project(l.v,n,v,t,D,128);
   launch(kb,(t*14*32+127)/128,128,q,l.qb,angles,t,14,pos);launch(kb,(t*2*32+127)/128,128,k,l.kb,angles,t,2,pos);
   launch(ks,(t*128+127)/128,128,k,v,l.vb,l.K,l.V,t,pos);launch(ka,t*14,64,q,l.K,l.V,att,t,pos);
   gpu.project(l.o,att,tmp,t,D,D);launch(kd,(t*D+127)/128,128,x,tmp,t*D);
   launch(kr,t,128,x,l.post,n,t,eps);gpu.project(l.g,n,g,t,D,F);gpu.project(l.u,n,u,t,D,F);launch(kf,(t*F+127)/128,128,g,u,t*F);gpu.project(l.down,g,tmp,t,F,D);launch(kd,(t*D+127)/128,128,x,tmp,t*D);
  }
  P last=x+size_t(t-1)*D*4;launch(kr,1,128,last,norm,n,1,eps);gpu.project(emb,n,logits,1,D,VOCAB);
  gpu.synchronize();V result(VOCAB);gpu.download(result.data(),logits,result.size()*4);return result;
 }
};
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("usage: d1-full-gpu kernels.cubin trace_dir");
 std::cout<<std::unitbuf<<std::setprecision(10);size_t vocab;double theta,eps;std::ifstream cfg("results/qwen/config.txt");if(!(cfg>>vocab>>theta>>eps)||vocab!=VOCAB)throw std::runtime_error("config");
 std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;while(f>>id){if(id<0||id>=VOCAB)throw std::runtime_error("token id");ids.push_back(id);}if(ids.size()<=5||ids.size()>MAX)throw std::runtime_error("fixture token count");
 std::vector<V> refs;for(int i=0;i<5;i++)refs.push_back(read("ref"+std::to_string(i),VOCAB));int prompt=int(ids.size())-5;
 auto start=std::chrono::steady_clock::now();Model m(argv[1],theta,eps);std::cout<<"D1_FULL_GPU_LOAD_S="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
 std::vector<double> rates,prefills;double maxerr=0;
 for(int j=0;j<4;j++){double total=0,prefill=0,err=0;for(int step=0;step<5;step++){int t=step?1:prompt,pos=step?prompt+step-1:0;V y;double elapsed=sec([&]{y=m.forward(ids.data()+pos,t,pos);});if(step)total+=elapsed;else prefill=elapsed;double e=0;for(int i=0;i<VOCAB;i++){if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite logits");e=std::max(e,std::abs(double(y[i])-refs[step][i]));}int token=int(std::max_element(y.begin(),y.end())-y.begin());std::cout<<"D1_FULL_GPU_STEP trial="<<j<<" step="<<step<<" seconds="<<elapsed<<" max_abs="<<e<<" token="<<token<<" expected="<<ids[prompt+step]<<"\n";if(e>.001||token!=ids[prompt+step])throw std::runtime_error("full GPU logits or token mismatch");err=std::max(err,e);}
 if(j){rates.push_back(4/total);prefills.push_back(prefill);}maxerr=std::max(maxerr,err);std::cout<<"D1_FULL_GPU_TRIAL trial="<<j<<" matched_tokens=5 decode_tok_s="<<4/total<<" prefill_s="<<prefill<<" max_abs="<<err<<"\n";}
 std::sort(rates.begin(),rates.end());std::sort(prefills.begin(),prefills.end());d1_long(argv[2],false,ids,VOCAB,[]{},[&](const int* tokens,int t,int pos){return m.forward(tokens,t,pos);});m.gpu.full_report();PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1_FULL_GPU_PEAK_RSS_BYTES="<<pm.PeakWorkingSetSize<<"\n";
 std::cout<<"D1_FULL_GPU_PASS matched_tokens=5 max_abs="<<maxerr<<" median_decode_tok_s="<<rates[1]<<" median_prefill_s="<<prefills[1]<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<"D1_FULL_GPU_ERROR "<<e.what()<<"\n";return 1;}}
