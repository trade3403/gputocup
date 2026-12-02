#include <cstdlib>
// D1.5c: mapped FP32 CPU prefix and resident CUDA suffix, runtime Qwen dimensions.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#include "d1_model_index.hpp"
#include "d1_cuda_full.hpp"
#include <array>
#include <immintrin.h>
#include <iomanip>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
using P=uint64_t;using V=std::vector<float>;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct Mapping{
 HANDLE file=INVALID_HANDLE_VALUE,map=nullptr;const unsigned char* base=nullptr;
 Mapping(const std::filesystem::path& p){file=CreateFileW(p.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("model file mapping open");map=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);if(!map){CloseHandle(file);throw std::runtime_error("model mapping");}base=static_cast<const unsigned char*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));if(!base){CloseHandle(map);CloseHandle(file);throw std::runtime_error("map view");}}
 ~Mapping(){if(base)UnmapViewOfFile(base);if(map)CloseHandle(map);if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);}
 Mapping(const Mapping&)=delete;Mapping& operator=(const Mapping&)=delete;
};
// D2.3 persistent row workers; exact BF16 expansion in AVX2 registers.
struct RowPool {
 std::mutex mu; std::condition_variable ready,done; std::vector<std::thread> workers;
 std::function<void(int)> task; unsigned epoch=0,remaining=0; bool stop=false;
 explicit RowPool(int count){try{for(int i=0;i<count;i++)workers.emplace_back([this,i]{
 unsigned seen=0;std::unique_lock<std::mutex> lock(mu);
 for(;;){ready.wait(lock,[&]{return stop||epoch!=seen;});if(stop)return;seen=epoch;
 lock.unlock();task(i);lock.lock();if(--remaining==0)done.notify_one();}
 });}catch(...){shutdown();throw;}}
 void shutdown(){{std::lock_guard<std::mutex> lock(mu);stop=true;}ready.notify_all();for(auto& t:workers)if(t.joinable())t.join();}
 ~RowPool(){shutdown();}
 void run(std::function<void(int)> f){std::unique_lock<std::mutex> lock(mu);task=std::move(f);remaining=unsigned(workers.size());++epoch;ready.notify_all();done.wait(lock,[&]{return remaining==0;});}
};
static float compact_dot(const uint16_t* w,const float* x,int k){
 __m256 a=_mm256_setzero_ps(),b=a;int j=0;
 for(;j+16<=k;j+=16){
 if(j+128<k)_mm_prefetch(reinterpret_cast<const char*>(w+j+128),_MM_HINT_T0);
 auto lo=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+j))),16));
 auto hi=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+j+8))),16));
 a=_mm256_fmadd_ps(lo,_mm256_loadu_ps(x+j),a);b=_mm256_fmadd_ps(hi,_mm256_loadu_ps(x+j+8),b);}
 alignas(32) float v[8];_mm256_store_ps(v,_mm256_add_ps(a,b));float sum=0;for(float z:v)sum+=z;
 for(;j<k;j++){uint32_t bits=uint32_t(w[j])<<16;float f;std::memcpy(&f,&bits,4);sum+=f*x[j];}return sum;
}
static std::pair<float,float> compact_dot_pair(const uint16_t* w,const uint16_t* u,const float* x,int k){
 __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;int j=0;
 for(;j+16<=k;j+=16){
 if(j+128<k){_mm_prefetch(reinterpret_cast<const char*>(w+j+128),_MM_HINT_T0);_mm_prefetch(reinterpret_cast<const char*>(u+j+128),_MM_HINT_T0);}
 auto cv=[](const uint16_t* p){return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),16));};
 auto xl=_mm256_loadu_ps(x+j),xh=_mm256_loadu_ps(x+j+8);
 a=_mm256_fmadd_ps(cv(w+j),xl,a);b=_mm256_fmadd_ps(cv(w+j+8),xh,b);
 c=_mm256_fmadd_ps(cv(u+j),xl,c);d=_mm256_fmadd_ps(cv(u+j+8),xh,d);
 }
 alignas(32) float va[8],vb[8];_mm256_store_ps(va,_mm256_add_ps(a,b));_mm256_store_ps(vb,_mm256_add_ps(c,d));float sa=0,sb=0;
 for(int i=0;i<8;i++){sa+=va[i];sb+=vb[i];}
 for(;j<k;j++){uint32_t wa=uint32_t(w[j])<<16,wb=uint32_t(u[j])<<16;float fa,fb;std::memcpy(&fa,&wa,4);std::memcpy(&fb,&wb,4);sa+=fa*x[j];sb+=fb*x[j];}return {sa,sb};
}
struct Blas{
 RowPool pool{12}; std::unordered_map<const float*,std::vector<uint16_t>> compact;
 size_t compact_cpu_bytes=0;
 void pack(const float* w,size_t count){if(compact.count(w))return;std::vector<uint16_t> b(count);for(size_t i=0;i<count;i++){uint32_t bits;std::memcpy(&bits,w+i,4);if(bits&65535u)throw std::runtime_error("CPU weight not exact BF16");b[i]=uint16_t(bits>>16);}compact_cpu_bytes+=count*2;compact.emplace(w,std::move(b));}

 HMODULE lib=nullptr;
 using Gemm=void(*)(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
 using Gemv=void(*)(int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
 Gemm gemm{};Gemv gemv{};
 template<class T>T sym(const char*n){auto p=reinterpret_cast<T>(GetProcAddress(lib,n));if(!p)throw std::runtime_error(std::string("BLAS missing ")+n);return p;}
 Blas(const char*path){auto p=std::filesystem::absolute(path);lib=LoadLibraryExW(p.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)throw std::runtime_error("OpenBLAS load");sym<void(*)(int)>("openblas_set_num_threads")(12);if(sym<int(*)()>("openblas_get_num_threads")()!=12)throw std::runtime_error("BLAS threads");gemm=sym<Gemm>("cblas_sgemm");gemv=sym<Gemv>("cblas_sgemv");std::cout<<"D1_NATIVE_BLAS "<<sym<const char*(*)()>("openblas_get_config")()<<"\n";}
 ~Blas(){if(lib)FreeLibrary(lib);}
 V project(const float*w,const V&x,int t,int k,int n){if(x.size()!=size_t(t)*k)throw std::runtime_error("projection shape");V y(size_t(t)*n);auto it=compact.find(w);if(it!=compact.end()){const auto* p=it->second.data();if(it->second.size()!=size_t(k)*n)throw std::runtime_error("compact CPU shape");pool.run([&](int worker){for(int row=n*worker/12;row<n*(worker+1)/12;row++)for(int token=0;token<t;token++)y[size_t(token)*n+row]=compact_dot(p+size_t(row)*k,x.data()+size_t(token)*k,k);});return y;}if(t==1)gemv(101,111,n,k,1,w,k,x.data(),1,0,y.data(),1);else gemm(101,111,112,t,n,k,1,x.data(),k,w,k,0,y.data(),n);return y;}
};
template<class T>struct Layer{T in{},post{},q{},k{},v{},o{},qb{},kb{},vb{},g{},u{},down{};};
struct CpuLayer{Layer<const float*> w;V K,Vcache;};
struct GpuLayer{Layer<P> w;P K{},Vcache{};};
static float dot8(const float* a,const float* b,int n){
 __m256 x=_mm256_setzero_ps(),y=x;int i=0;
 for(;i+16<=n;i+=16){x=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),x);y=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),y);}
 alignas(32) float v[8];_mm256_store_ps(v,_mm256_add_ps(x,y));float sum=0;for(float z:v)sum+=z;for(;i<n;i++)sum+=a[i]*b[i];return sum;
}
struct Dispatcher {
 std::mutex mu;std::condition_variable cv;std::function<void(int)> fn;bool pending=false,stop=false;std::thread worker;
 Dispatcher():worker([this]{std::unique_lock<std::mutex> l(mu);for(;;){cv.wait(l,[&]{return stop||pending;});if(stop)return;l.unlock();fn(0);l.lock();pending=false;cv.notify_all();}}){}
 void start(std::function<void(int)> f){std::lock_guard<std::mutex> l(mu);fn=std::move(f);pending=true;cv.notify_all();}
 void finish(){std::unique_lock<std::mutex> l(mu);cv.wait(l,[&]{return !pending;});}
 ~Dispatcher(){finish();{std::lock_guard<std::mutex> l(mu);stop=true;}cv.notify_all();worker.join();}
};

struct Engine{
 Dispatcher dispatch;
 struct Shard {int rows,k,n;std::vector<uint16_t> cpu;};
 std::unordered_map<P,Shard> shards;
 size_t shard_cpu_bytes=0; uint64_t shard_calls=0; double shard_wall=0;
 static int ratio(const char* name,int fallback){const char* v=std::getenv(name);if(!v)return fallback;std::string z(v);size_t end=0;int n=std::stoi(z,&end);if(end!=z.size()||n<5||n>75)throw std::runtime_error("invalid shard ratio");return n;}
 static int pct(const std::string& key){static const int gu=ratio("D2_GATE_UP_PCT",20),down=ratio("D2_DOWN_PCT",40);if(key.find("mlp.gate_proj.weight")!=std::string::npos||key.find("mlp.up_proj.weight")!=std::string::npos)return gu;if(key.find("mlp.down_proj.weight")!=std::string::npos)return down;return 0;}
 static size_t gpu_weight_bytes(const D1ModelIndex::Tensor& t,const std::string& key){int p=pct(key);if(p)return (size_t(t.dims[0])-size_t(t.dims[0])*p/100)*size_t(t.dims[1])*2;return size_t(t.bytes)/(key.find("proj.weight")!=std::string::npos||key=="model.embed_tokens.weight"||key=="lm_head.weight"?2:1);}

 D1ModelIndex m;Mapping mapping;Blas blas;D1CudaFull gpu;
 int D,F,L,H,K,A,N,W,split,ctx=4096,batch=32;float eps;
 std::vector<CpuLayer> cpu;std::vector<GpuLayer> cuda;V rope;
 const float* emb{};P output{},norm{},angles{},x{},n{},q{},k{},v{},att{},tmp{},g{},u{},logits{};
 void *kc{}; size_t compact_bytes=0; std::unordered_map<P,bool> compact_weights;
 void *kr{},*kb{},*ks{},*ka{},*kd{},*kf{};
 double attention_s=0, cpu_s=0,upload_s=0,gpu_s=0,download_s=0;uint64_t calls=0,activation_bytes=0,logit_bytes=0;
 const float* ptr(const std::string& key){return reinterpret_cast<const float*>(mapping.base+m.tensors.at(key).offset);}
 P load(const std::string&key){const auto&t=m.tensors.at(key);bool matrix=key.find("proj.weight")!=std::string::npos||key=="model.embed_tokens.weight"||key=="lm_head.weight";if(!matrix){auto p=gpu.device_alloc(size_t(t.bytes));gpu.upload(p,ptr(key),size_t(t.bytes));return p;}size_t count=t.bytes/4;std::vector<uint16_t> b(count);for(size_t i=0;i<count;i++){uint32_t u;std::memcpy(&u,ptr(key)+i,4);if(u&65535u)throw std::runtime_error("nonexact BF16 weight");b[i]=uint16_t(u>>16);}int rows=pct(key)?int(t.dims[0])*pct(key)/100:0;size_t prefix=rows?size_t(rows)*t.dims[1]:0;auto p=gpu.device_alloc((count-prefix)*2);gpu.upload(p,b.data()+prefix,(count-prefix)*2);compact_weights[p]=true;compact_bytes+=(count-prefix)*2;if(rows){shard_cpu_bytes+=prefix*2;shards.emplace(p,Shard{rows,int(t.dims[1]),int(t.dims[0]),std::vector<uint16_t>(b.begin(),b.begin()+prefix)});}return p;}
 P buf(size_t count){return gpu.device_alloc(count*4);}
 template<class T,class Fn>Layer<T> layer(int i,Fn f){auto p="model.layers."+std::to_string(i)+".";return {f(p+"input_layernorm.weight"),f(p+"post_attention_layernorm.weight"),f(p+"self_attn.q_proj.weight"),f(p+"self_attn.k_proj.weight"),f(p+"self_attn.v_proj.weight"),f(p+"self_attn.o_proj.weight"),f(p+"self_attn.q_proj.bias"),f(p+"self_attn.k_proj.bias"),f(p+"self_attn.v_proj.bias"),f(p+"mlp.gate_proj.weight"),f(p+"mlp.up_proj.weight"),f(p+"mlp.down_proj.weight")};}
 template<class... T>void launch(void*f,unsigned blocks,unsigned threads,T... args){void* a[]={static_cast<void*>(&args)...};gpu.kernel(f,blocks,threads,a);}
 void project(P w,P in,P out,int t,int k,int n){
 auto it=shards.find(w);if(it!=shards.end()){
 auto begin=Clock::now();auto& sh=it->second;if(sh.k!=k||sh.n!=n)throw std::runtime_error("shard shape");int g=n-sh.rows;V host(size_t(t)*k),cy(size_t(t)*sh.rows);gpu.synchronize();gpu.download(host.data(),in,host.size()*4);
 dispatch.start([&](int){blas.pool.run([&](int worker){for(int row=sh.rows*worker/12;row<sh.rows*(worker+1)/12;row++)for(int token=0;token<t;token++)cy[size_t(token)*sh.rows+row]=compact_dot(sh.cpu.data()+size_t(row)*k,host.data()+size_t(token)*k,k);});});
 try{for(int token=0;token<t;token++){P xi=in+size_t(token)*k*4,yi=out+(size_t(token)*n+sh.rows)*4;int one=1;void* args[]={&w,&xi,&yi,&one,&k,&g};if(gpu.launch(kc,(g+3)/4,1,1,128,1,1,0,nullptr,args,nullptr))throw std::runtime_error("split GPU launch");}gpu.synchronize();}catch(...){dispatch.finish();throw;}
 dispatch.finish();for(int token=0;token<t;token++)gpu.upload(out+size_t(token)*n*4,cy.data()+size_t(token)*sh.rows,size_t(sh.rows)*4);++shard_calls;shard_wall+=elapsed(begin);return;}
if(!compact_weights.count(w)){gpu.project(w,in,out,t,k,n);return;}void* args[]={&w,&in,&out,&t,&k,&n};if(gpu.launch(kc,(n+3)/4,t,1,128,1,1,0,nullptr,args,nullptr))throw std::runtime_error("compact launch");}
 // D2.4e: share normalized input and one CPU dispatch across gate/up.
 V pair_host,pair_gate;
 uint64_t fused_calls=0; uint64_t pair_calls=0;double pair_s=0;
 void project_pair(P wg,P wu,P in,P og,P ou,int t,int k,int n){
  auto gi=shards.find(wg),ui=shards.find(wu);
  if(gi==shards.end()||ui==shards.end()){project(wg,in,og,t,k,n);project(wu,in,ou,t,k,n);return;}
  auto start=Clock::now();auto& a=gi->second;auto& b=ui->second;
  if(a.k!=k||b.k!=k||a.n!=n||b.n!=n||a.rows!=b.rows)throw std::runtime_error("pair shard shape");
  int c=a.rows,g=n-c;
  pair_host.resize(size_t(t)*k);pair_gate.resize(size_t(t)*c);
  gpu.synchronize();gpu.download(pair_host.data(),in,pair_host.size()*4);
  dispatch.start([&](int){blas.pool.run([&](int worker){
    for(int row=c*worker/12;row<c*(worker+1)/12;row++)for(int token=0;token<t;token++){
     const float* x=pair_host.data()+size_t(token)*k;size_t ix=size_t(token)*c+row;
     auto dots=compact_dot_pair(a.cpu.data()+size_t(row)*k,b.cpu.data()+size_t(row)*k,x,k);float ag=dots.first,au=dots.second;
     pair_gate[ix]=ag/(1.0f+std::exp(-ag))*au;
    }
  });});
  try{
   for(int token=0;token<t;token++){
    P xi=in+size_t(token)*k*4, yg=og+(size_t(token)*n+c)*4,yu=ou+(size_t(token)*n+c)*4;int one=1;
    void* ga[]={&wg,&xi,&yg,&one,&k,&g};void* ua[]={&wu,&xi,&yu,&one,&k,&g};
    if(gpu.launch(kc,(g+3)/4,1,1,128,1,1,0,nullptr,ga,nullptr)||gpu.launch(kc,(g+3)/4,1,1,128,1,1,0,nullptr,ua,nullptr))throw std::runtime_error("paired launch");
   }
   gpu.synchronize();
  }catch(...){dispatch.finish();throw;}
  dispatch.finish();
  for(int token=0;token<t;token++){
   gpu.upload(og+size_t(token)*n*4,pair_gate.data()+size_t(token)*c,size_t(c)*4);
   
  }
  ++fused_calls;++pair_calls;shard_calls+=2;double dt=elapsed(start);pair_s+=dt;shard_wall+=dt;
 }
 static unsigned grid(int n){return unsigned((n+127)/128);}
 Engine(const char*idx,const char*model,const char*cubin,const char*openblas,int gl):m(idx,model),mapping(std::filesystem::path(model)),blas(openblas),D(m.D),F(m.Ffn),L(m.L),H(m.H),K(m.K),A(m.A),N(m.V),W(K*A),split(L-gl),eps(float(m.eps)){
  // D2.3: restore full context; CPU compact matrices reduce weight traffic.
  if(gl==0){
   size_t free=0,total=0; using Info=int(WINAPI*)(size_t*,size_t*);
   auto info=reinterpret_cast<Info>(GetProcAddress(GetModuleHandleW(L"nvcuda.dll"),"cuMemGetInfo_v2"));
   if(!info||info(&free,&total))throw std::runtime_error("auto split memory query");
   const size_t reserve=512ull*1024*1024;
   auto bytes=[&](const std::string& key)->size_t{const auto&t=m.tensors.at(key);return gpu_weight_bytes(t,key);};
   size_t need=bytes(m.tied?"model.embed_tokens.weight":"lm_head.weight")+bytes("model.norm.weight")+4ull*(size_t(ctx)*A+size_t(batch)*(5ull*D+2ull*W+2ull*F)+N);
   size_t budget=free>reserve?free-reserve:0;
   char cap[32]{};DWORD caplen=GetEnvironmentVariableA("D1_GPU_BUDGET_MIB",cap,sizeof(cap));
   if(caplen){if(caplen>=sizeof(cap)||std::string(cap).find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid GPU budget");auto mib=std::stoull(cap);if(!mib||mib>1048576)throw std::runtime_error("GPU budget range");budget=std::min(budget,size_t(mib)*1024*1024);}
   std::cout<<"D1_AUTO_BUDGET bytes="<<budget<<"\n";
   for(int i=L-1;i>=0;--i){size_t cost=8ull*ctx*W;layer<size_t>(i,[&](const std::string&key){cost+=bytes(key);return size_t(0);});if(need>budget||cost>budget-need)break;need+=cost;++gl;}
   if(gl==0)throw std::runtime_error("auto split insufficient GPU budget");
   split=L-gl;std::cout<<"D1_AUTO_SPLIT free_bytes="<<free<<" reserve_bytes="<<reserve<<" estimated_bytes="<<need<<" gpu_layers="<<gl<<"\\n";
  }
  if(gl<=0||gl>L||m.context<ctx||(A!=64&&A!=128)||D>8192||F>65536)throw std::runtime_error("native split/config");
  gpu.load_module(cubin);kc=gpu.function("compact_project");kr=gpu.function("rms");kb=gpu.function("bias_rope");ks=gpu.function("kv_store");ka=gpu.function("attention");kd=gpu.function("add");kf=gpu.function("swiglu");
  emb=ptr("model.embed_tokens.weight");rope.resize(size_t(ctx)*A);
  for(int r=0;r<ctx;r++)for(int j=0;j<A/2;j++){double z=r/std::pow(m.theta,double(2*j)/A);rope[r*A+j]=float(std::cos(z));rope[r*A+j+A/2]=float(std::sin(z));}
  for(int i=0;i<split;i++)cpu.push_back({layer<const float*>(i,[&](const std::string&s){auto p=ptr(s);if(s.find("proj.weight")!=std::string::npos)blas.pack(p,m.tensors.at(s).bytes/4);return p;}),V(size_t(ctx)*W),V(size_t(ctx)*W)});
  for(int i=split;i<L;i++)cuda.push_back({layer<P>(i,[&](const std::string&s){return load(s);}),buf(size_t(ctx)*W),buf(size_t(ctx)*W)});
  // Keep final projection resident on GPU; tied embedding CPU access stays mapped.
  output=load(m.tied?"model.embed_tokens.weight":"lm_head.weight");norm=load("model.norm.weight");angles=buf(rope.size());gpu.upload(angles,rope.data(),rope.size()*4);
  x=buf(size_t(batch)*D);n=buf(size_t(batch)*D);q=buf(size_t(batch)*D);k=buf(size_t(batch)*W);v=buf(size_t(batch)*W);att=buf(size_t(batch)*D);tmp=buf(size_t(batch)*D);g=buf(size_t(batch)*F);u=buf(size_t(batch)*F);logits=buf(N);
  gpu.synchronize();std::cout<<"D2_4D_SHARDS count="<<shards.size()<<" cpu_bytes="<<shard_cpu_bytes<<"\n";std::cout<<"D2_CPU_COMPACT_BYTES "<<blas.compact_cpu_bytes<<"\\n";std::cout<<"D1_GPU_COMPACT_BYTES "<<compact_bytes<<"\n";std::cout<<"D1_NATIVE_LAYOUT cpu_layers="<<split<<" gpu_layers="<<gl<<" output_gpu=1 ctx="<<ctx<<" batch="<<batch<<" head_dim="<<A<<"\n";gpu.full_report();
 }
 V rms(const V&z,const float*w,int t){V y(z.size());for(int r=0;r<t;r++){float ss=0;for(int j=0;j<D;j++){float a=z[r*D+j];ss+=a*a;}float a=1.0f/std::sqrt(ss/float(D)+eps);for(int j=0;j<D;j++)y[r*D+j]=z[r*D+j]*a*w[j];}return y;}
 void bias_rope(V&z,const float*b,int t,int heads,int pos){for(int r=0;r<t;r++)for(int h=0;h<heads;h++)for(int j=0;j<A/2;j++){int i=(r*heads+h)*A+j;float a=z[i]+b[h*A+j],v=z[i+A/2]+b[h*A+j+A/2],c=rope[(pos+r)*A+j],s=rope[(pos+r)*A+j+A/2];z[i]=a*c-v*s;z[i+A/2]=v*c+a*s;}}
 void add(V&x,const V&y){if(x.size()!=y.size())throw std::runtime_error("residual");for(size_t i=0;i<x.size();i++)x[i]+=y[i];}
 void cpu_block(V&z,CpuLayer&l,int t,int pos){
  auto&w=l.w;auto n=rms(z,w.in,t),q=blas.project(w.q,n,t,D,D),k=blas.project(w.k,n,t,D,W),v=blas.project(w.v,n,t,D,W);
  bias_rope(q,w.qb,t,H,pos);bias_rope(k,w.kb,t,K,pos);
  for(int i=0;i<t*W;i++){l.K[pos*W+i]=k[i];l.Vcache[pos*W+i]=v[i]+w.vb[i%W];}
  auto attention_start=Clock::now(); V a(size_t(t)*D),score(pos+t);float scale=1.0f/std::sqrt(float(A));
  for(int r=0;r<t;r++)for(int h=0;h<H;h++){int kh=h/(H/K),len=pos+r+1;float mx=-3.402823466e38f;const float* qp=q.data()+(r*H+h)*A;
   for(int j=0;j<len;j++){float s=0;const float* kp=l.K.data()+(j*K+kh)*A;s=dot8(qp,kp,A);score[j]=s*scale;mx=std::max(mx,score[j]);}
   float den=0;for(int j=0;j<len;j++){score[j]=std::exp(score[j]-mx);den+=score[j];}
   for(int j=0;j<len;j++)score[j]/=den;
   for(int d=0;d<A;d+=8){__m256 acc=_mm256_setzero_ps();for(int j=0;j<len;j++)acc=_mm256_fmadd_ps(_mm256_set1_ps(score[j]),_mm256_loadu_ps(l.Vcache.data()+(j*K+kh)*A+d),acc);_mm256_storeu_ps(a.data()+(r*H+h)*A+d,acc);}
  }
  attention_s+=elapsed(attention_start); add(z,blas.project(w.o,a,t,D,D));n=rms(z,w.post,t);auto g=blas.project(w.g,n,t,D,F),u=blas.project(w.u,n,t,D,F);for(size_t i=0;i<g.size();i++)g[i]=g[i]/(1.0f+std::exp(-g[i]))*u[i];add(z,blas.project(w.down,g,t,F,D));
 }
 V forward(const int*ids,int t,int pos){
  if(t<1||t>batch||pos<0||pos+t>ctx)throw std::runtime_error("context");
  auto start=Clock::now();V z(size_t(t)*D);for(int r=0;r<t;r++){if(ids[r]<0||ids[r]>=N)throw std::runtime_error("token");std::copy_n(emb+size_t(ids[r])*D,D,z.data()+r*D);}
  for(auto&l:cpu)cpu_block(z,l,t,pos);cpu_s+=elapsed(start);
  start=Clock::now();gpu.upload(x,z.data(),z.size()*4);upload_s+=elapsed(start);activation_bytes+=z.size()*4;
  start=Clock::now();
  for(auto&l:cuda){auto&w=l.w;
   launch(kr,t,128,x,w.in,n,t,D,eps);project(w.q,n,q,t,D,D);project(w.k,n,k,t,D,W);project(w.v,n,v,t,D,W);
   launch(kb,grid(t*H*A/2),128,q,w.qb,angles,t,H,A,pos);launch(kb,grid(t*K*A/2),128,k,w.kb,angles,t,K,A,pos);
   launch(ks,grid(t*W),128,k,v,w.vb,l.K,l.Vcache,t,W,pos);launch(ka,t*H,A,q,l.K,l.Vcache,att,t,pos,H,K,A);
   project(w.o,att,tmp,t,D,D);launch(kd,grid(t*D),128,x,tmp,t*D);
   launch(kr,t,128,x,w.post,n,t,D,eps);project_pair(w.g,w.u,n,g,u,t,D,F);if(shards.count(w.g)&&shards.count(w.u)){int c=shards.at(w.g).rows;for(int token=0;token<t;token++){P gg=g+(size_t(token)*F+c)*4,uu=u+(size_t(token)*F+c)*4;launch(kf,grid(F-c),128,gg,uu,F-c);}}else{launch(kf,grid(t*F),128,g,u,t*F);}project(w.down,g,tmp,t,F,D);launch(kd,grid(t*D),128,x,tmp,t*D);
  }
  P last=x+size_t(t-1)*D*4;launch(kr,1,128,last,norm,n,1,D,eps);project(output,n,logits,1,D,N);gpu.synchronize();gpu_s+=elapsed(start);
  start=Clock::now();V y(N);gpu.download(y.data(),logits,y.size()*4);download_s+=elapsed(start);logit_bytes+=y.size()*4;++calls;return y;
 }
};
int main(int argc,char**argv){try{
 std::cout<<"D2_4I_CONFIG gate_up="<<Engine::ratio("D2_GATE_UP_PCT",20)<<" down="<<Engine::ratio("D2_DOWN_PCT",40)<<"\n";
 if(argc!=8)throw std::runtime_error("usage: d1-native index model cubin openblas prompt.txt reference.bin gpu_layers");
 std::cout<<std::unitbuf<<std::setprecision(10);
 auto load=Clock::now();Engine m(argv[1],argv[2],argv[3],argv[4],std::stoi(argv[7]));std::cout<<"D1_NATIVE_LOAD_S "<<elapsed(load)<<"\n";
 std::ifstream f(argv[5]);std::vector<int> prompt;int id;while(f>>id)prompt.push_back(id);if(prompt.size()!=32||!f.eof())throw std::runtime_error("prompt fixture");
 std::map<int,std::vector<double>> rates;std::vector<double> prefills;double overall=0;
 for(int trial=0;trial<4;trial++){
  std::ifstream ref(argv[6],std::ios::binary);if(!ref)throw std::runtime_error("CPU reference open");
  int next=0;double sum=0,prefill=0,err=0;V expected(m.N);
  for(int step=0;step<=1024;step++){
   auto start=Clock::now();auto y=m.forward(step?&next:prompt.data(),step?1:32,step?32+step-1:0);double t=elapsed(start);if(step)sum+=t;else prefill=t;
   int32_t token=-1;if(!ref.read(reinterpret_cast<char*>(&token),4)||!ref.read(reinterpret_cast<char*>(expected.data()),m.N*4))throw std::runtime_error("CPU reference read");
   for(int i=0;i<m.N;i++){if(!std::isfinite(y[i])||!std::isfinite(expected[i]))throw std::runtime_error("nonfinite logits");err=std::max(err,std::abs(double(y[i])-expected[i]));}
   next=int(std::max_element(y.begin(),y.end())-y.begin());
   if(next!=token||err>.001){std::cout<<"D1_NATIVE_MISMATCH trial="<<trial<<" step="<<step<<" max_abs="<<err<<" actual="<<next<<" expected="<<token<<"\n";throw std::runtime_error("CPU reference mismatch");}
   if(step==256||step==512||step==1024){if(trial)rates[step].push_back(step/sum);std::cout<<"D1_LONG1024_TRIAL mode=native trial="<<trial<<" decode="<<step<<" matched="<<step+1<<" tok_s="<<step/sum<<" prefill_s="<<prefill<<" max_abs="<<err<<"\n";}
  }
  if(ref.peek()!=EOF)throw std::runtime_error("reference trailing data");
  if(trial)prefills.push_back(prefill);overall=std::max(overall,err);
 }
 std::sort(prefills.begin(),prefills.end());
 std::cout<<"D2_4H_DUAL_DOT calls="<<m.fused_calls<<"\n";std::cout<<"D2_4F_FUSED calls="<<m.fused_calls<<"\n";if(!m.fused_calls)throw std::runtime_error("no fused calls");std::cout<<"D2_4E_PAIR calls="<<m.pair_calls<<" wall_s="<<m.pair_s<<"\n";if(!m.pair_calls)throw std::runtime_error("no pair calls");std::cout<<"D2_4D_TIMES calls="<<m.shard_calls<<" wall_s="<<m.shard_wall<<"\n";if(!m.shard_calls)throw std::runtime_error("no shard calls");m.gpu.full_report();PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1_NATIVE_RSS peak_bytes="<<pm.PeakWorkingSetSize<<"\n";
 std::cout<<"D1_NATIVE_TIMES calls="<<m.calls<<" cpu_prefix_s="<<m.cpu_s<<" cpu_attention_s="<<m.attention_s<<" upload_s="<<m.upload_s<<" gpu_suffix_and_sync_s="<<m.gpu_s<<" download_s="<<m.download_s<<" activation_bytes="<<m.activation_bytes<<" logits_bytes="<<m.logit_bytes<<"\n";
 for(int d:{256,512,1024}){auto&r=rates[d];if(r.size()!=3)throw std::runtime_error("trial count");std::sort(r.begin(),r.end());std::cout<<"D1_LONG1024_PASS mode=native ctx="<<m.ctx<<" prompt=32 decode="<<d<<" matched="<<d+1<<" median_tok_s="<<r[1]<<" median_prefill_s="<<prefills[1]<<" max_abs="<<overall<<"\n";}return 0;
 }catch(const std::exception&e){std::cerr<<"D1_NATIVE_HYBRID_ERROR "<<e.what()<<"\n";return 1;}}
