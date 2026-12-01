#pragma once
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <windows.h>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
class D1OpenCLResident {
 HMODULE lib{};cl_device_id dev{};cl_context ctx{};cl_command_queue queue{};cl_program prog{};cl_kernel kernel{};
#define FN(n) decltype(&::n) n##_{}
 FN(clGetPlatformIDs);FN(clGetDeviceIDs);FN(clGetDeviceInfo);FN(clCreateContext);FN(clCreateCommandQueue);FN(clCreateProgramWithSource);FN(clBuildProgram);FN(clGetProgramBuildInfo);FN(clCreateKernel);FN(clCreateBuffer);FN(clSetKernelArg);FN(clEnqueueWriteBuffer);FN(clEnqueueReadBuffer);FN(clEnqueueNDRangeKernel);FN(clFinish);FN(clReleaseMemObject);FN(clReleaseKernel);FN(clReleaseProgram);FN(clReleaseCommandQueue);FN(clReleaseContext);
#undef FN
 struct Weight{cl_mem p;size_t bytes;};std::unordered_map<const float*,Weight> weights;cl_mem input{},output{};size_t inbytes=0,outbytes=0,weightbytes=0;cl_ulong totalmem=0,maxalloc=0;uint64_t calls=0;double upload_s=0,io_s=0,compute_s=0;
 template<class T>T sym(const char*n){auto p=reinterpret_cast<T>(GetProcAddress(lib,n));if(!p)throw std::runtime_error(std::string("missing ")+n);return p;}
 static void ok(cl_int e,const char*n){if(e!=CL_SUCCESS)throw std::runtime_error(std::string(n)+" status="+std::to_string(e));}
 template<class F>static double elapsed(F f){auto a=std::chrono::steady_clock::now();f();return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();}
 cl_mem alloc(size_t bytes,cl_mem_flags flags){if(!bytes||bytes>maxalloc)throw std::runtime_error("OpenCL allocation exceeds max single buffer");cl_int e=0;auto b=clCreateBuffer_(ctx,flags,bytes,nullptr,&e);ok(e,"buffer");return b;}
 void reserve(cl_mem&p,size_t&have,size_t bytes,cl_mem_flags flags){if(bytes<=have)return;if(p)ok(clReleaseMemObject_(p),"free workspace");p=nullptr;have=0;p=alloc(bytes,flags);have=bytes;}
 public:
 uint64_t weight_uploads=0;
 D1OpenCLResident(){
  lib=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)throw std::runtime_error("OpenCL loader absent");
#define GET(n) n##_=sym<decltype(n##_)>(#n)
  GET(clGetPlatformIDs);GET(clGetDeviceIDs);GET(clGetDeviceInfo);GET(clCreateContext);GET(clCreateCommandQueue);GET(clCreateProgramWithSource);GET(clBuildProgram);GET(clGetProgramBuildInfo);GET(clCreateKernel);GET(clCreateBuffer);GET(clSetKernelArg);GET(clEnqueueWriteBuffer);GET(clEnqueueReadBuffer);GET(clEnqueueNDRangeKernel);GET(clFinish);GET(clReleaseMemObject);GET(clReleaseKernel);GET(clReleaseProgram);GET(clReleaseCommandQueue);GET(clReleaseContext);
#undef GET
  cl_uint np=0;ok(clGetPlatformIDs_(0,nullptr,&np),"platform count");std::vector<cl_platform_id> pp(np);ok(clGetPlatformIDs_(np,pp.data(),nullptr),"platform list");
  char name[256]{};for(auto p:pp){cl_uint nd=0;auto e=clGetDeviceIDs_(p,CL_DEVICE_TYPE_GPU,0,nullptr,&nd);if(e==CL_DEVICE_NOT_FOUND)continue;ok(e,"device count");std::vector<cl_device_id> dd(nd);ok(clGetDeviceIDs_(p,CL_DEVICE_TYPE_GPU,nd,dd.data(),nullptr),"devices");for(auto d:dd){cl_uint v=0;ok(clGetDeviceInfo_(d,CL_DEVICE_VENDOR_ID,sizeof(v),&v,nullptr),"vendor");if(v!=4098)continue;ok(clGetDeviceInfo_(d,CL_DEVICE_NAME,sizeof(name),name,nullptr),"name");std::string s(name);if(s.find("gfx804")==std::string::npos&&s.find("RX 550")==std::string::npos&&s.find("RX550")==std::string::npos)continue;dev=d;break;}if(dev)break;}
  if(!dev)throw std::runtime_error("expected RX550 GPU missing");
  ok(clGetDeviceInfo_(dev,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(totalmem),&totalmem,nullptr),"total memory");ok(clGetDeviceInfo_(dev,CL_DEVICE_MAX_MEM_ALLOC_SIZE,sizeof(maxalloc),&maxalloc,nullptr),"max allocation");size_t wg=0;ok(clGetDeviceInfo_(dev,CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof(wg),&wg,nullptr),"workgroup");if(wg<64)throw std::runtime_error("workgroup insufficient");
  cl_int e=0;ctx=clCreateContext_(nullptr,1,&dev,nullptr,nullptr,&e);ok(e,"context");queue=clCreateCommandQueue_(ctx,dev,0,&e);ok(e,"queue");
  const char* src=R"CLC(
#pragma OPENCL FP_CONTRACT OFF
__kernel __attribute__((reqd_work_group_size(64,1,1))) void project(__global const float* w,__global const float* x,__global float* y,int k,int n){
 size_t group=get_group_id(0);uint lane=get_local_id(0);size_t row=group%n,t=group/n;
 __local float part[64];float s=0.0f;
 for(int i=lane;i<k;i+=64)s+=w[row*k+i]*x[t*k+i];
 part[lane]=s;barrier(CLK_LOCAL_MEM_FENCE);
 for(uint stride=32;stride>0;stride>>=1){if(lane<stride)part[lane]+=part[lane+stride];barrier(CLK_LOCAL_MEM_FENCE);}
 if(lane==0)y[group]=part[0];
})CLC";
  prog=clCreateProgramWithSource_(ctx,1,&src,nullptr,&e);ok(e,"program");e=clBuildProgram_(prog,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);if(e){size_t n=0;clGetProgramBuildInfo_(prog,dev,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);std::vector<char> log(n+1);clGetProgramBuildInfo_(prog,dev,CL_PROGRAM_BUILD_LOG,n,log.data(),nullptr);std::cerr<<log.data()<<"\n";ok(e,"build");}kernel=clCreateKernel_(prog,"project",&e);ok(e,"kernel");
  std::cout<<"D1_OPENCL_RESIDENT_DEVICE="<<name<<" total_bytes="<<totalmem<<" max_alloc_bytes="<<maxalloc<<"\n";
 }
 void matmul(const float*x,const float*w,float*y,size_t t,size_t k,size_t n){
  size_t wb=n*k*4,xb=t*k*4,yb=t*n*4;auto it=weights.find(w);
  if(it==weights.end()){auto b=alloc(wb,CL_MEM_READ_ONLY);upload_s+=elapsed([&]{ok(clEnqueueWriteBuffer_(queue,b,CL_TRUE,0,wb,w,0,nullptr,nullptr),"weight upload");});it=weights.emplace(w,Weight{b,wb}).first;weightbytes+=wb;++weight_uploads;}
  if(it->second.bytes!=wb)throw std::runtime_error("weight pointer shape changed");reserve(input,inbytes,xb,CL_MEM_READ_ONLY);reserve(output,outbytes,yb,CL_MEM_WRITE_ONLY);cl_mem W=it->second.p;int K=int(k),N=int(n);
  io_s+=elapsed([&]{ok(clEnqueueWriteBuffer_(queue,input,CL_TRUE,0,xb,x,0,nullptr,nullptr),"input");});
  ok(clSetKernelArg_(kernel,0,sizeof(W),&W),"arg W");ok(clSetKernelArg_(kernel,1,sizeof(input),&input),"arg X");ok(clSetKernelArg_(kernel,2,sizeof(output),&output),"arg Y");ok(clSetKernelArg_(kernel,3,sizeof(K),&K),"arg K");ok(clSetKernelArg_(kernel,4,sizeof(N),&N),"arg N");
  size_t local=64,global=t*n*local;compute_s+=elapsed([&]{ok(clEnqueueNDRangeKernel_(queue,kernel,1,nullptr,&global,&local,0,nullptr,nullptr),"dispatch");ok(clFinish_(queue),"finish");});
  io_s+=elapsed([&]{ok(clEnqueueReadBuffer_(queue,output,CL_TRUE,0,yb,y,0,nullptr,nullptr),"output");});++calls;
 }
 void report(){std::cout<<"D1_OPENCL_RESIDENT_STATS weight_bytes="<<weightbytes<<" weight_uploads="<<weight_uploads<<" workspace_bytes="<<inbytes+outbytes<<" total_device_bytes="<<totalmem<<" calls="<<calls<<" weight_upload_s="<<upload_s<<" io_s="<<io_s<<" compute_s="<<compute_s<<"\n";}
 ~D1OpenCLResident(){if(clReleaseMemObject_){for(auto&p:weights)clReleaseMemObject_(p.second.p);if(input)clReleaseMemObject_(input);if(output)clReleaseMemObject_(output);}if(kernel)clReleaseKernel_(kernel);if(prog)clReleaseProgram_(prog);if(queue)clReleaseCommandQueue_(queue);if(ctx)clReleaseContext_(ctx);if(lib)FreeLibrary(lib);}
};
