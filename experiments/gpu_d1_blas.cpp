// Strict FP32 BLAS comparison on actual Windows nodes. No installed toolkit required.
#define main d1_baseline_main
#include "gpu_d1_probe.cpp"
#undef main
#include <filesystem>
#include <thread>
#include <cstdlib>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
using Ptr=uint64_t;
template<class T> T sym(HMODULE m,const char*n){return load<T>(m,n);}
struct LocalLib{HMODULE m{};LocalLib(const std::filesystem::path&p){m=LoadLibraryExW(std::filesystem::absolute(p).c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);if(!m)throw std::runtime_error("local DLL load failed: "+p.string()+" error="+std::to_string(GetLastError()));}~LocalLib(){if(m)FreeLibrary(m);}};
std::vector<Case> shapes(){return {{"gemm256",0,256,256,65536,65536,65536,2.*256*256*256},{"gemm1024",0,1024,1024,1048576,1048576,1048576,2.*1024*1024*1024},{"gemv1024x896",1,1024,896,1024*896,896,1024,2.*1024*896},{"gemv4864x896",1,4864,896,4864*896,896,4864,2.*4864*896}};}
void inputs(const Case&c,std::vector<float>&a,std::vector<float>&b){for(size_t j=0;j<a.size();j++)a[j]=val(j);for(size_t j=0;j<b.size();j++)b[j]=val(j+7);}
void host(const std::filesystem::path&path){
 LocalLib lib(path);using Set=void(*)(int);using Get=int(*)();using Config=const char*(*)();using Gemm=void(*)(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);using Gemv=void(*)(int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
 auto set=sym<Set>(lib.m,"openblas_set_num_threads");auto get=sym<Get>(lib.m,"openblas_get_num_threads");auto cfg=sym<Config>(lib.m,"openblas_get_config");auto gemm=sym<Gemm>(lib.m,"cblas_sgemm");auto gemv=sym<Gemv>(lib.m,"cblas_sgemv");std::cout<<"D1BLAS_CONFIG "<<cfg()<<"\n";
 for(auto c:shapes()){std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);inputs(c,a,b);cpu(c,a,b,ref);for(int nt:{1,4,8,12,24}){if(nt>int(std::thread::hardware_concurrency()))continue;set(nt);int actual=get();if(actual!=nt)throw std::runtime_error("thread count mismatch");std::vector<double>t;for(int j=0;j<4;j++){double s=seconds([&]{if(c.op==0)gemm(101,111,111,c.n,c.n,c.k,1,a.data(),c.k,b.data(),c.n,0,o.data(),c.n);else gemv(101,111,c.n,c.k,1,a.data(),c.k,b.data(),1,0,o.data(),1);});validate(o,ref);std::cout<<"\n";if(j)t.push_back(s);}report(c,"openblas",t);std::cout<<" threads="<<actual<<"\n";}}
 std::cout<<"D1_OPENBLAS_PASS\n";
}
void gpu(const std::filesystem::path&path){
 if(!SetEnvironmentVariableA("NVIDIA_TF32_OVERRIDE","0")||_putenv_s("NVIDIA_TF32_OVERRIDE","0"))throw std::runtime_error("TF32 override");
 Lib l(L"nvcuda.dll");if(!l.h)throw std::runtime_error("CUDA driver unavailable");
 using Init=int(WINAPI*)(unsigned);using Get=int(WINAPI*)(int*,int);using Retain=int(WINAPI*)(void**,int);using SetCtx=int(WINAPI*)(void*);using Release=int(WINAPI*)(int);using Alloc=int(WINAPI*)(Ptr*,size_t);using Free=int(WINAPI*)(Ptr);using H2D=int(WINAPI*)(Ptr,const void*,size_t);using D2H=int(WINAPI*)(void*,Ptr,size_t);using Sync=int(WINAPI*)();using Info=int(WINAPI*)(size_t*,size_t*);
 ck(sym<Init>(l.h,"cuInit")(0),"cuInit");int dev=0;ck(sym<Get>(l.h,"cuDeviceGet")(&dev,0),"device");void* ctx=nullptr;ck(sym<Retain>(l.h,"cuDevicePrimaryCtxRetain")(&ctx,dev),"retain primary");auto set=sym<SetCtx>(l.h,"cuCtxSetCurrent");ck(set(ctx),"current");
 auto alloc=sym<Alloc>(l.h,"cuMemAlloc_v2");auto free=sym<Free>(l.h,"cuMemFree_v2");auto h2d=sym<H2D>(l.h,"cuMemcpyHtoD_v2");auto d2h=sym<D2H>(l.h,"cuMemcpyDtoH_v2");auto sync=sym<Sync>(l.h,"cuCtxSynchronize");auto info=sym<Info>(l.h,"cuMemGetInfo_v2");
 {LocalLib lib(path);using Create=int(WINAPI*)(void**);using Destroy=int(WINAPI*)(void*);using SetMath=int(WINAPI*)(void*,int);using GetMath=int(WINAPI*)(void*,int*);using Version=int(WINAPI*)(void*,int*);using Gemm=int(WINAPI*)(void*,int,int,int,int,int,const float*,Ptr,int,Ptr,int,const float*,Ptr,int);using Gemv=int(WINAPI*)(void*,int,int,int,const float*,Ptr,int,Ptr,int,const float*,Ptr,int);
 auto create=sym<Create>(lib.m,"cublasCreate_v2");auto destroy=sym<Destroy>(lib.m,"cublasDestroy_v2");auto gemm=sym<Gemm>(lib.m,"cublasSgemm_v2");auto gemv=sym<Gemv>(lib.m,"cublasSgemv_v2");void*h=nullptr;ck(create(&h),"create BLAS");ck(sym<SetMath>(lib.m,"cublasSetMathMode")(h,2),"pedantic math");int mode=-1,version=0;ck(sym<GetMath>(lib.m,"cublasGetMathMode")(h,&mode),"get math");ck(sym<Version>(lib.m,"cublasGetVersion_v2")(h,&version),"version");if(mode!=2)throw std::runtime_error("not pedantic");std::cout<<"D1_CUBLAS_VERSION="<<version<<" math="<<mode<<" TF32_OVERRIDE=0\n";
 float alpha=1,beta=0;size_t f=0,total=0;ck(info(&f,&total),"memory");std::cout<<"D1_CUDA_FREE_BEFORE="<<f<<" total="<<total<<"\n";
 for(auto c:shapes()){std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);inputs(c,a,b);cpu(c,a,b,ref);Ptr A=0,B=0,C=0;ck(alloc(&A,a.size()*4),"A");ck(alloc(&B,b.size()*4),"B");ck(alloc(&C,o.size()*4),"C");ck(h2d(A,a.data(),a.size()*4),"upload A");ck(h2d(B,b.data(),b.size()*4),"upload B");std::vector<double>t,w,r;
 for(int j=0;j<4;j++){double ws=seconds([&]{ck(h2d(A,a.data(),a.size()*4),"upload A");ck(h2d(B,b.data(),b.size()*4),"upload B");});double s=seconds([&]{if(c.op==0)ck(gemm(h,0,0,c.n,c.n,c.k,&alpha,B,c.n,A,c.k,&beta,C,c.n),"sgemm");else ck(gemv(h,1,c.k,c.n,&alpha,A,c.k,B,1,&beta,C,1),"sgemv");ck(sync(),"sync");});double rs=seconds([&]{ck(d2h(o.data(),C,o.size()*4),"download");});validate(o,ref);std::cout<<"\n";if(j){t.push_back(s);w.push_back(ws);r.push_back(rs);}}
 ck(info(&f,&total),"memory");report(c,"cublas_pedantic",t);std::cout<<" h2d_GBps="<<(a.size()+b.size())*4/med(w)/1e9<<" d2h_GBps="<<o.size()*4/med(r)/1e9<<" allocated_bytes="<<(a.size()+b.size()+o.size())*4<<" free_after_compute="<<f<<"\n";ck(free(A),"free");ck(free(B),"free");ck(free(C),"free");}
 ck(destroy(h),"destroy BLAS");}ck(set(nullptr),"clear ctx");ck(sym<Release>(l.h,"cuDevicePrimaryCtxRelease_v2")(dev),"release");std::cout<<"D1_CUBLAS_PASS\n";
}
int main(int argc,char**argv){try{std::cout<<std::setprecision(9);if(argc!=3)throw std::runtime_error("usage: d1-blas cpu|cuda absolute-dll");if(std::string(argv[1])=="cpu")host(argv[2]);else if(std::string(argv[1])=="cuda")gpu(argv[2]);else throw std::runtime_error("unknown backend");PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1BLAS_PEAK_RSS="<<pm.PeakWorkingSetSize<<"\n";return 0;}catch(const std::exception&e){std::cerr<<"D1BLAS_ERROR "<<e.what()<<"\n";return 1;}}
