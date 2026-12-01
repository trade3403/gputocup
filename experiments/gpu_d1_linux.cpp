// D1 portable x64 FP32 diagnostics. System drivers only; no installed SDK required.
#define CL_TARGET_OPENCL_VERSION 120
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <sys/resource.h>
#include <CL/cl.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
template<class F> double seconds(F f){auto a=Clock::now();f();return std::chrono::duration<double>(Clock::now()-a).count();}
template<class T> T load(void* h,const char* n){auto f=reinterpret_cast<T>(dlsym(h,n));if(!f)throw std::runtime_error(std::string("missing ")+n);return f;}
struct Lib{void* h;explicit Lib(const char* n):h(dlopen(n,RTLD_NOW|RTLD_LOCAL)){}~Lib(){if(h)dlclose(h);}};
void ck(int e,const char* s){if(e)throw std::runtime_error(std::string(s)+" code="+std::to_string(e));}
double med(std::vector<double> a){std::sort(a.begin(),a.end());return a[1];}
void validate(const std::vector<float>& a,const std::vector<float>& b){float max=0;for(size_t i=0;i<a.size();++i){float d=std::abs(a[i]-b[i]);if(!std::isfinite(a[i])||d>0.001f+0.0001f*std::abs(b[i]))throw std::runtime_error("FP32 mismatch index="+std::to_string(i));max=std::max(max,d);}std::cout<<" max_abs="<<max;}
float val(size_t i){return float(int(i%31)-15)/32.0f;}
struct Case{const char* name;int op,n,k;size_t na,nb,nc;double flops;};
std::vector<Case> cases={{"gemm",0,256,256,65536,65536,65536,2.*256*256*256},{"gemv",1,1024,896,1024*896,896,1024,2.*1024*896},{"conv3x3",2,256,3,256*256,9,254*254,2.*254*254*9},{"attention",3,64,32,64*32,2*64*32,64*32,4.*64*64*32*32},{"copy",4,0,0,4194304,1,4194304,0}};
void cpu(const Case& c,const std::vector<float>& a,const std::vector<float>& b,std::vector<float>& out){
 for(size_t id=0;id<c.nc;++id){float z=0;int n=c.n,k=c.k,i=int(id);
 if(c.op==0){int row=i/n,col=i%n;for(int t=0;t<k;++t)z+=a[row*k+t]*b[t*n+col];}
 else if(c.op==1){for(int t=0;t<k;++t)z+=a[i*k+t]*b[t];}
 else if(c.op==2){int row=i/(n-2),col=i%(n-2);for(int y=0;y<3;++y)for(int x=0;x<3;++x)z+=a[(row+y)*n+col+x]*b[y*3+x];}
 else if(c.op==3){int q=i/k,col=i%k;float den=0;for(int j=0;j<n;++j){float s=0;for(int t=0;t<k;++t)s+=a[q*k+t]*b[j*k+t];float w=std::exp(s/std::sqrt(float(k)));den+=w;z+=w*b[n*k+j*k+col];}z/=den;}
 else z=a[id];out[id]=z;}
}
const char* kernel=R"CLC(
__kernel void bench(__global const float* a,__global const float* b,__global float* out,int op,int n,int k,int count){
 int i=get_global_id(0);if(i>=count)return;float z=0;
 if(op==0){int r=i/n,c=i%n;for(int t=0;t<k;t++)z+=a[r*k+t]*b[t*n+c];}
 else if(op==1){for(int t=0;t<k;t++)z+=a[i*k+t]*b[t];}
 else if(op==2){int r=i/(n-2),c=i%(n-2);for(int y=0;y<3;y++)for(int x=0;x<3;x++)z+=a[(r+y)*n+c+x]*b[y*3+x];}
 else if(op==3){int q=i/k,c=i%k;float den=0;for(int j=0;j<n;j++){float s=0;for(int t=0;t<k;t++)s+=a[q*k+t]*b[j*k+t];float w=exp(s/sqrt((float)k));den+=w;z+=w*b[n*k+j*k+c];}z/=den;}
 else z=a[i];out[i]=z;
})CLC";
void report(const Case& c,const char* backend,const std::vector<double>& t){double m=med(t);if(!(m>0))throw std::runtime_error("bad timer");std::cout<<"D1_RESULT backend="<<backend<<" op="<<c.name<<" seconds="<<m<<" trials="<<t[0]<<","<<t[1]<<","<<t[2]<<" gflops="<<c.flops/m/1e9;if(c.op==4)std::cout<<" logical_GBps="<<2.*c.nc*4/m/1e9;}
void cpu_bench(){for(auto c:cases){std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);for(size_t i=0;i<a.size();++i)a[i]=val(i);for(size_t i=0;i<b.size();++i)b[i]=val(i+7);cpu(c,a,b,ref);std::vector<double> t;for(int j=0;j<3;++j){t.push_back(seconds([&]{cpu(c,a,b,o);}));validate(o,ref);std::cout<<"\n";}report(c,"cpu_scalar",t);std::cout<<"\n";}}
void opencl(){
 Lib l("libOpenCL.so.1");if(!l.h){std::cout<<"OPENCL_UNAVAILABLE\n";return;}
#define CLF(n) auto n=load<decltype(&::n)>(l.h,#n)
 CLF(clGetPlatformIDs);CLF(clGetDeviceIDs);CLF(clGetDeviceInfo);CLF(clCreateContext);CLF(clCreateCommandQueue);CLF(clCreateProgramWithSource);CLF(clBuildProgram);CLF(clGetProgramBuildInfo);CLF(clCreateKernel);CLF(clCreateBuffer);CLF(clSetKernelArg);CLF(clEnqueueWriteBuffer);CLF(clEnqueueReadBuffer);CLF(clEnqueueNDRangeKernel);CLF(clFinish);CLF(clReleaseMemObject);CLF(clReleaseKernel);CLF(clReleaseProgram);CLF(clReleaseCommandQueue);CLF(clReleaseContext);
 cl_uint np=0;cl_int e=clGetPlatformIDs(0,nullptr,&np);if(e==-1001){std::cout<<"OPENCL_NO_PLATFORM\n";return;}ck(e,"platforms");if(!np){std::cout<<"OPENCL_NO_PLATFORM\n";return;}std::vector<cl_platform_id> pp(np);ck(clGetPlatformIDs(np,pp.data(),nullptr),"platform list");
 int tested=0;
 for(auto p:pp){cl_uint nd=0;e=clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&nd);if(e==CL_DEVICE_NOT_FOUND)continue;ck(e,"device count");std::vector<cl_device_id> dd(nd);ck(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,nd,dd.data(),nullptr),"devices");
 for(auto d:dd){auto str=[&](cl_device_info what){size_t n=0;ck(clGetDeviceInfo(d,what,0,nullptr,&n),"info size");std::vector<char>s(n+1);ck(clGetDeviceInfo(d,what,n,s.data(),nullptr),"info");return std::string(s.data());};cl_ulong mem=0;ck(clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(mem),&mem,nullptr),"memory");auto name=str(CL_DEVICE_NAME);cl_uint vendor_id=0;ck(clGetDeviceInfo(d,CL_DEVICE_VENDOR_ID,sizeof(vendor_id),&vendor_id,nullptr),"vendor ID");std::cout<<"OPENCL_DEVICE name="<<std::quoted(name)<<" vendor="<<std::quoted(str(CL_DEVICE_VENDOR))<<" version="<<std::quoted(str(CL_DEVICE_VERSION))<<" driver="<<std::quoted(str(CL_DRIVER_VERSION))<<" total_bytes="<<mem<<"\n";
 auto ctx=clCreateContext(nullptr,1,&d,nullptr,nullptr,&e);ck(e,"context");auto q=clCreateCommandQueue(ctx,d,0,&e);ck(e,"queue");auto prog=clCreateProgramWithSource(ctx,1,&kernel,nullptr,&e);ck(e,"program");e=clBuildProgram(prog,1,&d,"",nullptr,nullptr);if(e){size_t n=0;clGetProgramBuildInfo(prog,d,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);std::vector<char>s(n+1);clGetProgramBuildInfo(prog,d,CL_PROGRAM_BUILD_LOG,n,s.data(),nullptr);std::cout<<s.data()<<"\n";ck(e,"build");}auto kr=clCreateKernel(prog,"bench",&e);ck(e,"kernel");
 for(auto c:cases){std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);for(size_t i=0;i<a.size();++i)a[i]=val(i);for(size_t i=0;i<b.size();++i)b[i]=val(i+7);cpu(c,a,b,ref);auto A=clCreateBuffer(ctx,CL_MEM_READ_ONLY,a.size()*4,nullptr,&e);ck(e,"A");auto B=clCreateBuffer(ctx,CL_MEM_READ_ONLY,b.size()*4,nullptr,&e);ck(e,"B");auto C=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,o.size()*4,nullptr,&e);ck(e,"C");auto wr=[&]{ck(clEnqueueWriteBuffer(q,A,CL_TRUE,0,a.size()*4,a.data(),0,nullptr,nullptr),"write");};auto rd=[&]{ck(clEnqueueReadBuffer(q,C,CL_TRUE,0,o.size()*4,o.data(),0,nullptr,nullptr),"read");};wr();ck(clEnqueueWriteBuffer(q,B,CL_TRUE,0,b.size()*4,b.data(),0,nullptr,nullptr),"write B");int count=int(c.nc);ck(clSetKernelArg(kr,0,sizeof(A),&A),"arg");ck(clSetKernelArg(kr,1,sizeof(B),&B),"arg");ck(clSetKernelArg(kr,2,sizeof(C),&C),"arg");ck(clSetKernelArg(kr,3,4,&c.op),"arg");ck(clSetKernelArg(kr,4,4,&c.n),"arg");ck(clSetKernelArg(kr,5,4,&c.k),"arg");ck(clSetKernelArg(kr,6,4,&count),"arg");size_t global=c.nc;auto run=[&]{ck(clEnqueueNDRangeKernel(q,kr,1,nullptr,&global,nullptr,0,nullptr,nullptr),"launch");ck(clFinish(q),"finish");};run();rd();validate(o,ref);std::cout<<"\n";std::vector<double> t,w,r;for(int j=0;j<3;++j){w.push_back(seconds(wr));t.push_back(seconds(run));r.push_back(seconds(rd));validate(o,ref);std::cout<<"\n";}report(c,"opencl_gpu",t);std::cout<<" device="<<std::quoted(name)<<" h2d_GBps="<<a.size()*4/med(w)/1e9<<" d2h_GBps="<<o.size()*4/med(r)/1e9<<" explicit_buffer_bytes="<<(a.size()+b.size()+o.size())*4<<"\n";clReleaseMemObject(A);clReleaseMemObject(B);clReleaseMemObject(C);}
 clReleaseKernel(kr);clReleaseProgram(prog);clReleaseCommandQueue(q);clReleaseContext(ctx);++tested;std::cout<<"OPENCL_COMPUTE_PASS device="<<std::quoted(name)<<" vendor_id="<<vendor_id<<"\n";}}
 std::cout<<"OPENCL_GPU_TESTED="<<tested<<"\n";
#undef CLF
}
void vk(){Lib l("libvulkan.so.1");if(!l.h){std::cout<<"VULKAN_UNAVAILABLE\n";return;}auto g=load<PFN_vkGetInstanceProcAddr>(l.h,"vkGetInstanceProcAddr");auto create=reinterpret_cast<PFN_vkCreateInstance>(g(nullptr,"vkCreateInstance"));VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;app.apiVersion=VK_API_VERSION_1_0;VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;VkInstance i{};ck(create(&ci,nullptr,&i),"vkCreateInstance");auto en=reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(g(i,"vkEnumeratePhysicalDevices"));auto prop=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(g(i,"vkGetPhysicalDeviceProperties"));auto mem=reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(g(i,"vkGetPhysicalDeviceMemoryProperties"));auto queues=reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(g(i,"vkGetPhysicalDeviceQueueFamilyProperties"));auto destroy=reinterpret_cast<PFN_vkDestroyInstance>(g(i,"vkDestroyInstance"));uint32_t n=0;auto status=en(i,&n,nullptr);if(status==VK_ERROR_INITIALIZATION_FAILED||status==VK_ERROR_INCOMPATIBLE_DRIVER){std::cout<<"VULKAN_ENUM_UNAVAILABLE code="<<status<<"\n";destroy(i,nullptr);return;}ck(status,"vk count");if(!n){std::cout<<"VULKAN_NO_DEVICE\n";destroy(i,nullptr);return;}std::vector<VkPhysicalDevice> dev(n);ck(en(i,&n,dev.data()),"vk devices");for(auto d:dev){VkPhysicalDeviceProperties p{};prop(d,&p);VkPhysicalDeviceMemoryProperties m{};mem(d,&m);uint64_t local=0;for(uint32_t j=0;j<m.memoryHeapCount;++j)if(m.memoryHeaps[j].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)local+=m.memoryHeaps[j].size;uint32_t q=0;queues(d,&q,nullptr);std::vector<VkQueueFamilyProperties> qp(q);queues(d,&q,qp.data());bool compute=false;for(auto x:qp)if(x.queueCount&&(x.queueFlags&VK_QUEUE_COMPUTE_BIT))compute=true;std::cout<<"VULKAN_DEVICE name="<<std::quoted(p.deviceName)<<" api="<<VK_VERSION_MAJOR(p.apiVersion)<<"."<<VK_VERSION_MINOR(p.apiVersion)<<"."<<VK_VERSION_PATCH(p.apiVersion)<<" vendor="<<p.vendorID<<" device="<<p.deviceID<<" type="<<p.deviceType<<" compute_queue="<<compute<<" local_heap_bytes="<<local<<"\n";}destroy(i,nullptr);}
int main(int argc,char**argv){std::cout<<std::unitbuf<<std::setprecision(9);if(argc!=2)return 2;try{std::string mode=argv[1];if(mode=="opencl")opencl();else if(mode=="vulkan")vk();else return 2;struct rusage u{};if(getrusage(RUSAGE_SELF,&u)==0)std::cout<<"D1_LINUX_PEAK_RSS_KIB="<<u.ru_maxrss<<"\n";std::cout<<"D1_LINUX_PROBE_DONE mode="<<mode<<"\n";return 0;}catch(const std::exception&e){std::cerr<<"D1_LINUX_PROBE_ERROR "<<e.what()<<"\n";return 1;}}
