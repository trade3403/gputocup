#pragma once
#include <windows.h>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>
#include <filesystem>
#include <stdexcept>
#include <iostream>
#include <chrono>
#include <limits>
// System CUDA driver and explicitly chosen verified cuBLAS redistributable.
class D1CudaFull {
 using P=uint64_t;using H=void*;
 template<class T> T sym(HMODULE h,const char*n){auto p=reinterpret_cast<T>(GetProcAddress(h,n));if(!p)throw std::runtime_error(std::string("missing ")+n);return p;}
 static void ok(int e,const char*n){if(e)throw std::runtime_error(std::string(n)+" status="+std::to_string(e));}
 HMODULE driver{},blas{};H ctx{},handle{};int device=0;
 using Alloc=int(WINAPI*)(P*,size_t);using Free=int(WINAPI*)(P);using H2D=int(WINAPI*)(P,const void*,size_t);using D2H=int(WINAPI*)(void*,P,size_t);using Sync=int(WINAPI*)();using Info=int(WINAPI*)(size_t*,size_t*);
 using Gemm=int(WINAPI*)(H,int,int,int,int,int,const float*,P,int,P,int,const float*,P,int);
 using Gemv=int(WINAPI*)(H,int,int,int,const float*,P,int,P,int,const float*,P,int);
 Alloc alloc{};Free freep{};H2D h2d{};D2H d2h{};Sync sync{};Info info{};Gemm gemm{};Gemv gemv{};
 struct Weight{P ptr;size_t bytes;};std::unordered_map<const float*,Weight> weights;
 P input{},output{};size_t inbytes=0,outbytes=0,weightbytes=0,totalmem=0,minfree=std::numeric_limits<size_t>::max();
 uint64_t calls=0;double uploads_s=0,io_s=0,compute_s=0;
 template<class F> static double elapsed(F f){auto a=std::chrono::steady_clock::now();f();return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();}
 void sample(){size_t f=0;ok(info(&f,&totalmem),"cuMemGetInfo");minfree=std::min(minfree,f);}
 void reserve(P& p,size_t& have,size_t need){if(need<=have)return;if(p)ok(freep(p),"free workspace");p=0;have=0;ok(alloc(&p,need),"allocate workspace");have=need;sample();}
 public:
 uint64_t weight_uploads=0;
 std::vector<P> owned;void* module=nullptr;size_t explicit_bytes=0;
 using Launch=int(WINAPI*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
 Launch launch{};
 P device_alloc(size_t bytes){P p=0;ok(alloc(&p,bytes),"device alloc");owned.push_back(p);explicit_bytes+=bytes;sample();return p;}
 void upload(P p,const void* src,size_t bytes){ok(h2d(p,src,bytes),"upload");}
 void download(void* dst,P p,size_t bytes){ok(d2h(dst,p,bytes),"download");}
 void synchronize(){ok(sync(),"synchronize");}
 void load_module(const char* path){using Load=int(WINAPI*)(void**,const char*);ok(sym<Load>(driver,"cuModuleLoad")(&module,path),"load cubin");launch=sym<Launch>(driver,"cuLaunchKernel");}
 void* function(const char* name){using Get=int(WINAPI*)(void**,void*,const char*);void* f=nullptr;ok(sym<Get>(driver,"cuModuleGetFunction")(&f,module,name),name);return f;}
 void kernel(void* f,unsigned gx,unsigned bx,void**args){ok(launch(f,gx,1,1,bx,1,1,0,nullptr,args,nullptr),"launch kernel");}
 void project(P W,P X,P Y,int t,int k,int n){float alpha=1,beta=0;if(t==1)ok(gemv(handle,1,k,n,&alpha,W,k,X,1,&beta,Y,1),"device sgemv");else ok(gemm(handle,1,0,n,t,k,&alpha,W,k,X,k,&beta,Y,n),"device sgemm");++calls;}
 void full_report(){sample();std::cout<<"D1_FULL_GPU_STATS explicit_device_bytes="<<explicit_bytes<<" sampled_min_free_bytes="<<minfree<<" total_device_bytes="<<totalmem<<" projection_calls="<<calls<<"\n";}

 D1CudaFull(){
  if(!SetEnvironmentVariableA("NVIDIA_TF32_OVERRIDE","0")||_putenv_s("NVIDIA_TF32_OVERRIDE","0"))throw std::runtime_error("TF32 override");
  driver=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!driver)throw std::runtime_error("CUDA driver missing");
  using Init=int(WINAPI*)(unsigned);using Dev=int(WINAPI*)(int*,int);using Name=int(WINAPI*)(char*,int,int);using Retain=int(WINAPI*)(H*,int);using Set=int(WINAPI*)(H);
  ok(sym<Init>(driver,"cuInit")(0),"cuInit");ok(sym<Dev>(driver,"cuDeviceGet")(&device,0),"device");char name[256]{};ok(sym<Name>(driver,"cuDeviceGetName")(name,256,device),"device name");if(std::string(name).find("RTX 3060")==std::string::npos)throw std::runtime_error("unexpected GPU");
  ok(sym<Retain>(driver,"cuDevicePrimaryCtxRetain")(&ctx,device),"retain");ok(sym<Set>(driver,"cuCtxSetCurrent")(ctx),"context");
  alloc=sym<Alloc>(driver,"cuMemAlloc_v2");freep=sym<Free>(driver,"cuMemFree_v2");h2d=sym<H2D>(driver,"cuMemcpyHtoD_v2");d2h=sym<D2H>(driver,"cuMemcpyDtoH_v2");sync=sym<Sync>(driver,"cuCtxSynchronize");info=sym<Info>(driver,"cuMemGetInfo_v2");
  char path[32768]{};DWORD n=GetEnvironmentVariableA("D1_CUBLAS_DLL",path,sizeof(path));if(!n||n>=sizeof(path))throw std::runtime_error("D1_CUBLAS_DLL missing");
  auto full=std::filesystem::absolute(path);blas=LoadLibraryExW(full.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);if(!blas)throw std::runtime_error("cuBLAS load "+std::to_string(GetLastError()));
  using Create=int(WINAPI*)(H*);using SetMath=int(WINAPI*)(H,int);using Get=int(WINAPI*)(H,int*);
  ok(sym<Create>(blas,"cublasCreate_v2")(&handle),"cublasCreate");ok(sym<SetMath>(blas,"cublasSetMathMode")(handle,2),"pedantic");int mode=-1,version=0;ok(sym<Get>(blas,"cublasGetMathMode")(handle,&mode),"math mode");ok(sym<Get>(blas,"cublasGetVersion_v2")(handle,&version),"version");if(mode!=2||version!=120205)throw std::runtime_error("cuBLAS mode/version");
  gemm=sym<Gemm>(blas,"cublasSgemm_v2");gemv=sym<Gemv>(blas,"cublasSgemv_v2");sample();
  std::cout<<"D1_CUDA_RESIDENT_DEVICE="<<name<<" version="<<version<<" pedantic="<<mode<<" TF32=0 initial_free="<<minfree<<"\n";
 }
 void matmul(const float*x,const float*w,float*y,size_t t,size_t k,size_t n){
  size_t wb=n*k*4,xb=t*k*4,yb=t*n*4;auto it=weights.find(w);
  if(it==weights.end()){P p=0;ok(alloc(&p,wb),"weight allocation");uploads_s+=elapsed([&]{ok(h2d(p,w,wb),"weight upload");});it=weights.emplace(w,Weight{p,wb}).first;weightbytes+=wb;++weight_uploads;sample();}
  if(it->second.bytes!=wb)throw std::runtime_error("weight pointer shape changed");
  reserve(input,inbytes,xb);reserve(output,outbytes,yb);P W=it->second.ptr;float alpha=1,beta=0;
  io_s+=elapsed([&]{ok(h2d(input,x,xb),"input upload");});
  compute_s+=elapsed([&]{if(t==1)ok(gemv(handle,1,int(k),int(n),&alpha,W,int(k),input,1,&beta,output,1),"sgemv");else ok(gemm(handle,1,0,int(n),int(t),int(k),&alpha,W,int(k),input,int(k),&beta,output,int(n)),"sgemm");ok(sync(),"sync");});
  io_s+=elapsed([&]{ok(d2h(y,output,yb),"output download");});++calls;
 }
 void report(){sample();std::cout<<"D1_CUDA_RESIDENT_STATS weight_bytes="<<weightbytes<<" weight_uploads="<<weight_uploads<<" workspace_bytes="<<inbytes+outbytes<<" sampled_min_free_bytes="<<minfree<<" total_device_bytes="<<totalmem<<" calls="<<calls<<" weight_upload_s="<<uploads_s<<" io_s="<<io_s<<" compute_s="<<compute_s<<"\n";}
 ~D1CudaFull(){if(sync)sync();if(module){using Unload=int(WINAPI*)(void*);sym<Unload>(driver,"cuModuleUnload")(module);}if(freep)for(auto p:owned)freep(p);if(handle){using Destroy=int(WINAPI*)(H);sym<Destroy>(blas,"cublasDestroy_v2")(handle);}if(freep){for(auto& p:weights)freep(p.second.ptr);if(input)freep(input);if(output)freep(output);}if(blas)FreeLibrary(blas);if(ctx){using Set=int(WINAPI*)(H);using Release=int(WINAPI*)(int);sym<Set>(driver,"cuCtxSetCurrent")(nullptr);sym<Release>(driver,"cuDevicePrimaryCtxRelease_v2")(device);}if(driver)FreeLibrary(driver);}
};
