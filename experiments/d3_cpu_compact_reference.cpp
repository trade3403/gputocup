// D3: independent memory-bounded CPU reference. Original BF16 words are losslessly
// stored as uint16_t, expanded to FP32 before multiplication; no BF16 arithmetic.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <omp.h>
#include <immintrin.h>
#include "d1_model_index.hpp"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <array>
#pragma comment(lib,"psapi.lib")
using V=std::vector<float>;
using Clock=std::chrono::steady_clock;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static float restore(uint16_t u){uint32_t b=uint32_t(u)<<16;float f;std::memcpy(&f,&b,4);return f;}
struct Weight {
 int rows=0,cols=0;
 std::vector<uint16_t> bits;
 V fp;
};
static float dot(const uint16_t* w,const float* x,int k){
 __m256 a[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
 int i=0;
 for(;i+32<=k;i+=32)for(int j=0;j<4;j++){
  auto q=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i+8*j))),16));
  a[j]=_mm256_add_ps(a[j],_mm256_mul_ps(q,_mm256_loadu_ps(x+i+8*j)));
 }
 alignas(32) float lanes[8];_mm256_store_ps(lanes,_mm256_add_ps(_mm256_add_ps(a[0],a[1]),_mm256_add_ps(a[2],a[3])));
 float sum=0;for(float f:lanes)sum+=f;for(;i<k;i++)sum+=restore(w[i])*x[i];return sum;
}
struct Layer { const Weight *in,*post,*q,*k,*v,*o,*qb,*kb,*vb,*gate,*up,*down; V keys,values; };
struct Ref {
 D1ModelIndex index; std::map<std::string,Weight> all;
 std::vector<Layer> layers; int D,F,H,K,A,W,N; static constexpr int C=4096; float eps;
 size_t resident=0; const Weight *embedding,*final_norm,*output;
 Ref(const char* idx,const char* file):index(idx,file),D(index.D),F(index.Ffn),H(index.H),K(index.K),A(index.A),W(K*A),N(index.V),eps(float(index.eps)){
  require(D==3584&&F==18944&&index.L==28&&H==28&&K==4&&A==128&&N==152064&&!index.tied,"7B shape");
  MEMORYSTATUSEX ms{};ms.dwLength=sizeof(ms);
  require(GlobalMemoryStatusEx(&ms)&&ms.ullAvailPhys>=16ull*1024*1024*1024,"CPU reference physical memory gate");
  omp_set_dynamic(0);omp_set_num_threads(12);
  std::ifstream f(file,std::ios::binary);require(bool(f),"model stream");
  V chunk(1024*1024);
  // Read in disk order. Do not map the whole 30 GB file or allocate a full FP32 matrix.
  std::vector<std::pair<uint64_t,std::string>> order;
  for(const auto& kv:index.tensors)order.emplace_back(kv.second.offset,kv.first);
  std::sort(order.begin(),order.end());
  for(const auto& key:order){
   const auto& name=key.second;const auto& t=index.tensors.at(name);auto& w=all[name];
   w.rows=int(t.dims[0]);w.cols=t.dims.size()==2?int(t.dims[1]):0;
   f.seekg(std::streamoff(t.offset));require(bool(f),"weight seek");
   size_t count=size_t(t.bytes/4);
   if(w.cols){
    w.bits.resize(count);
    for(size_t start=0;start<count;){
     size_t n=std::min(chunk.size(),count-start);
     require(bool(f.read(reinterpret_cast<char*>(chunk.data()),std::streamsize(n*4))),"weight read");
     for(size_t j=0;j<n;j++){uint32_t b;std::memcpy(&b,&chunk[j],4);require(!(b&65535u)&&std::isfinite(chunk[j]),"nonexact BF16 matrix");w.bits[start+j]=uint16_t(b>>16);}
     start+=n;
    }
    resident+=count*2;
   }else{
    w.fp.resize(count);require(bool(f.read(reinterpret_cast<char*>(w.fp.data()),std::streamsize(t.bytes))),"vector read");
    for(float v:w.fp)require(std::isfinite(v),"nonfinite vector");
    resident+=t.bytes;
   }
  }
  auto get=[&](const std::string& s){return &all.at(s);};
  embedding=get("model.embed_tokens.weight");final_norm=get("model.norm.weight");output=get("lm_head.weight");
  for(int i=0;i<index.L;i++){
   std::string p="model.layers."+std::to_string(i)+".";
   layers.push_back({get(p+"input_layernorm.weight"),get(p+"post_attention_layernorm.weight"),get(p+"self_attn.q_proj.weight"),get(p+"self_attn.k_proj.weight"),get(p+"self_attn.v_proj.weight"),get(p+"self_attn.o_proj.weight"),get(p+"self_attn.q_proj.bias"),get(p+"self_attn.k_proj.bias"),get(p+"self_attn.v_proj.bias"),get(p+"mlp.gate_proj.weight"),get(p+"mlp.up_proj.weight"),get(p+"mlp.down_proj.weight"),V(size_t(C)*W),V(size_t(C)*W)});
  }
  std::cout<<"D3_CPU_COMPACT_BYTES "<<resident<<" kv_bytes="<<uint64_t(2)*C*W*index.L*4<<"\n";
 }
 V matrix(const Weight* w,const V& x,int t) const {
  require(w->cols>0&&x.size()==size_t(t)*w->cols,"matvec shape");V y(size_t(t)*w->rows);
  const int n=w->rows,k=w->cols;
  #pragma omp parallel for schedule(static)
  for(int r=0;r<n;r++){
   const auto* p=w->bits.data()+size_t(r)*k;
   for(int i=0;i<t;i++)y[size_t(i)*n+r]=dot(p,x.data()+size_t(i)*k,k);
  }
  return y;
 }
 V normalize(const V& x,const Weight* w,int t) const {
  V y(x.size());for(int i=0;i<t;i++){
   float s=0;for(int j=0;j<D;j++){float v=x[size_t(i)*D+j];s+=v*v;}
   float scale=1/std::sqrt(s/float(D)+eps);
   for(int j=0;j<D;j++)y[size_t(i)*D+j]=x[size_t(i)*D+j]*scale*w->fp[j];
  }return y;
 }
 void rotate(V& x,const Weight* bias,int t,int heads,int pos) const {
  for(int i=0;i<t;i++)for(int h=0;h<heads;h++)for(int j=0;j<A/2;j++){
   size_t p=(size_t(i)*heads+h)*A+j;float a=x[p]+bias->fp[h*A+j],b=x[p+A/2]+bias->fp[h*A+j+A/2];
   double theta=double(pos+i)*std::pow(index.theta,-double(2*j)/A);float c=float(std::cos(theta)),s=float(std::sin(theta));
   x[p]=a*c-b*s;x[p+A/2]=a*s+b*c;
  }
 }
 static void add(V& a,const V& b){require(a.size()==b.size(),"residual shape");for(size_t i=0;i<a.size();i++)a[i]+=b[i];}
 V forward(const int* ids,int t,int pos){
  require(t>0&&pos>=0&&pos+t<=C,"context");V x(size_t(t)*D);
  for(int i=0;i<t;i++){require(ids[i]>=0&&ids[i]<N,"token range");for(int j=0;j<D;j++)x[size_t(i)*D+j]=restore(embedding->bits[size_t(ids[i])*D+j]);}
  for(auto& l:layers){
   V z=normalize(x,l.in,t),q=matrix(l.q,z,t),k=matrix(l.k,z,t),v=matrix(l.v,z,t);
   rotate(q,l.qb,t,H,pos);rotate(k,l.kb,t,K,pos);
   for(int i=0;i<t;i++)for(int j=0;j<W;j++){l.keys[size_t(pos+i)*W+j]=k[size_t(i)*W+j];l.values[size_t(pos+i)*W+j]=v[size_t(i)*W+j]+l.vb->fp[j];}
   V att(size_t(t)*D);
   #pragma omp parallel for schedule(static)
   for(int row=0;row<t*H;row++){
    int token=row/H,head=row%H,kh=head/(H/K),len=pos+token+1;
    V scores(len);float mx=-3.402823466e38f;const float* qp=q.data()+size_t(row)*A;
    for(int p=0;p<len;p++){const float* kp=l.keys.data()+size_t(p)*W+kh*A;float sum=0;for(int j=0;j<A;j++)sum+=qp[j]*kp[j];scores[p]=sum/std::sqrt(float(A));mx=std::max(mx,scores[p]);}
    float den=0;for(float& s:scores){s=std::exp(s-mx);den+=s;}
    for(int p=0;p<len;p++){float s=scores[p]/den;const float* vp=l.values.data()+size_t(p)*W+kh*A;for(int j=0;j<A;j++)att[size_t(row)*A+j]+=s*vp[j];}
   }
   add(x,matrix(l.o,att,t));z=normalize(x,l.post,t);auto g=matrix(l.gate,z,t),u=matrix(l.up,z,t);
   for(size_t j=0;j<g.size();j++)g[j]=(g[j]/(1+std::exp(-g[j])))*u[j];
   add(x,matrix(l.down,g,t));
  }
  V last(x.end()-D,x.end());return matrix(output,normalize(last,final_norm,1),1);
 }
};
static void verify(std::istream& f,const V& y,int token,double& err,int step){
 int32_t id=-1;V expected(y.size());require(bool(f.read(reinterpret_cast<char*>(&id),4))&&bool(f.read(reinterpret_cast<char*>(expected.data()),std::streamsize(expected.size()*4))),"reference read");
 for(size_t i=0;i<y.size();i++){require(std::isfinite(expected[i])&&std::isfinite(y[i]),"nonfinite logits");err=std::max(err,std::abs(double(y[i])-expected[i]));}
 if(token!=id||err>.001){std::cout<<"D3_CPU_REFERENCE_MISMATCH step="<<step<<" actual="<<token<<" expected="<<id<<" max_abs="<<err<<"\n";throw std::runtime_error("reference mismatch");}
}
int main(int argc,char** argv){try{
 require(argc==6,"usage: reference index gguf prompt prior-llama-trace output-trace");
 std::cout<<std::unitbuf<<std::setprecision(10);auto start=Clock::now();Ref ref(argv[1],argv[2]);std::cout<<"D3_CPU_LOAD_S "<<seconds(start)<<"\n";
 std::ifstream p(argv[3]);std::vector<int> prompt;int id;while(p>>id)prompt.push_back(id);require(prompt.size()==32&&p.eof(),"prompt");
 std::ifstream anchor(argv[4],std::ios::binary);require(bool(anchor),"independent llama anchor");
 std::map<int,std::vector<double>> rates;std::vector<double> pre;double anchor_error=0,overall=0;
 for(int trial=0;trial<4;trial++){
  std::ofstream wr;std::ifstream rd;
  if(!trial){wr.open(argv[5],std::ios::binary|std::ios::trunc);require(bool(wr),"trace output");}
  else{rd.open(argv[5],std::ios::binary);require(bool(rd),"trace input");}
  int next=0;double sum=0,prefill=0,err=0;
  for(int step=0;step<=1024;step++){
   auto t=Clock::now();auto y=ref.forward(step?&next:prompt.data(),step?1:32,step?31+step:0);double dt=seconds(t);
   if(step)sum+=dt;else prefill=dt;
   for(float v:y)require(std::isfinite(v),"nonfinite output");
   int token=int(std::max_element(y.begin(),y.end())-y.begin());
   if(!trial&&step<=256){verify(anchor,y,token,anchor_error,step);if(step==256)std::cout<<"D3_CPU_LLAMA_ANCHOR_PASS matched=257 max_abs="<<anchor_error<<"\n";}
   if(!trial){int32_t tok=token;wr.write(reinterpret_cast<const char*>(&tok),4);wr.write(reinterpret_cast<const char*>(y.data()),std::streamsize(y.size()*4));require(bool(wr),"trace write");}
   else verify(rd,y,token,err,step);
   next=token;
   if(step==256||step==512||step==1024){if(trial)rates[step].push_back(step/sum);std::cout<<"D1_LONG1024_TRIAL mode=cpu trial="<<trial<<" decode="<<step<<" matched="<<step+1<<" tok_s="<<step/sum<<" prefill_s="<<prefill<<" max_abs="<<err<<"\n";}
  }
  if(!trial){wr.flush();require(bool(wr),"trace flush");}
  else require(rd.peek()==EOF,"trace trailing");
  if(trial)pre.push_back(prefill);overall=std::max(overall,err);
 }
 std::sort(pre.begin(),pre.end());
 for(int d:{256,512,1024}){auto& v=rates[d];require(v.size()==3,"trial count");std::sort(v.begin(),v.end());std::cout<<"D1_LONG1024_PASS mode=cpu ctx=4096 prompt=32 decode="<<d<<" matched="<<d+1<<" median_tok_s="<<v[1]<<" median_prefill_s="<<pre[1]<<" max_abs="<<overall<<"\n";}
 PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D3_CPU_RSS peak_bytes="<<pm.PeakWorkingSetSize<<"\n";
 std::cout<<"D3_CPU_FP32_REFERENCE_PASS storage=exact_bf16 arithmetic=fp32 context=4096\n";return 0;
 }catch(const std::exception& e){std::cerr<<"D3_CPU_ERROR "<<e.what()<<"\n";return 1;}}
