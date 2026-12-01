// DirectML native GEMM FP32 on the existing system runtime; explicit D3D12 GPU buffers.
#define main d1_baseline_main
#include "gpu_d1_probe.cpp"
#undef main
#include <d3d12.h>
#include <dxgi1_4.h>
#include <DirectML.h>
#include <wrl/client.h>
#include <array>
#include <cstring>
#include <filesystem>
#pragma comment(lib,"d3d12.lib")
#pragma comment(lib,"dxgi.lib")
using Microsoft::WRL::ComPtr;
void hr(HRESULT v,const char*n){if(FAILED(v))throw std::runtime_error(std::string(n)+" HRESULT="+std::to_string(uint32_t(v)));}
#define HR(x) hr((x),#x)
struct Event {HANDLE h=CreateEventW(nullptr,FALSE,FALSE,nullptr);~Event(){if(h)CloseHandle(h);}};
struct Tensor {std::array<UINT,4> dims;DML_BUFFER_TENSOR_DESC b{};DML_TENSOR_DESC t{};Tensor(UINT m,UINT n):dims{1,1,m,n}{b.DataType=DML_TENSOR_DATA_TYPE_FLOAT32;b.Flags=DML_TENSOR_FLAG_NONE;b.DimensionCount=4;b.Sizes=dims.data();b.TotalTensorSizeInBytes=uint64_t(m)*n*4;t.Type=DML_TENSOR_TYPE_BUFFER;t.Desc=&b;}};
struct Engine {
 ComPtr<ID3D12Device> dev;ComPtr<ID3D12CommandQueue> q;ComPtr<ID3D12CommandAllocator> ca;ComPtr<ID3D12GraphicsCommandList> cmd;ComPtr<ID3D12Fence> fence;ComPtr<IDMLDevice> dml;ComPtr<IDMLCommandRecorder> rec;Event event;UINT64 tick=0;
 void init(UINT vendor){
  ComPtr<IDXGIFactory4> factory;HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));ComPtr<IDXGIAdapter1> adapter;
  bool found=false;for(UINT i=0;;i++){HRESULT e=factory->EnumAdapters1(i,&adapter);if(e==DXGI_ERROR_NOT_FOUND)break;HR(e);DXGI_ADAPTER_DESC1 d{};HR(adapter->GetDesc1(&d));if(d.VendorId!=vendor||(d.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)){adapter.Reset();continue;}D3D_FEATURE_LEVEL levels[]={D3D_FEATURE_LEVEL_12_1,D3D_FEATURE_LEVEL_12_0,D3D_FEATURE_LEVEL_11_1,D3D_FEATURE_LEVEL_11_0};for(auto level:levels){HRESULT h=D3D12CreateDevice(adapter.Get(),level,IID_PPV_ARGS(&dev));std::cout<<"D1DML_D3D_LEVEL="<<unsigned(level)<<" HRESULT="<<uint32_t(h)<<"\n";if(SUCCEEDED(h))break;}if(!dev)throw std::runtime_error("D3D12 device creation failed");D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};HRESULT oh=dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS,&opts,sizeof(opts));std::cout<<"D1DML_D3D_OPTIONS_HRESULT="<<uint32_t(oh)<<" resource_binding_tier="<<unsigned(opts.ResourceBindingTier)<<"\n";std::wcout<<L"D1DML_DEVICE name="<<d.Description<<L" vendor="<<d.VendorId<<L" device="<<d.DeviceId<<L" dedicated_bytes="<<d.DedicatedVideoMemory<<L"\n";found=true;break;}
  if(!found)throw std::runtime_error("expected hardware adapter absent");
  D3D12_COMMAND_QUEUE_DESC qd{};qd.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;HR(dev->CreateCommandQueue(&qd,IID_PPV_ARGS(&q)));HR(dev->CreateCommandAllocator(qd.Type,IID_PPV_ARGS(&ca)));HR(dev->CreateCommandList(0,qd.Type,ca.Get(),nullptr,IID_PPV_ARGS(&cmd)));HR(cmd->Close());HR(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));if(!event.h)throw std::runtime_error("event");
 }
 void initDML(HMODULE dll){using Create=HRESULT(WINAPI*)(ID3D12Device*,DML_CREATE_DEVICE_FLAGS,REFIID,void**);using Create1=HRESULT(WINAPI*)(ID3D12Device*,DML_CREATE_DEVICE_FLAGS,DML_FEATURE_LEVEL,REFIID,void**);auto create1=reinterpret_cast<Create1>(GetProcAddress(dll,"DMLCreateDevice1"));HRESULT h=E_NOINTERFACE;if(create1){h=create1(dev.Get(),DML_CREATE_DEVICE_FLAG_NONE,DML_FEATURE_LEVEL_1_0,IID_PPV_ARGS(&dml));std::cout<<"D1DML_CREATE1_HRESULT="<<uint32_t(h)<<"\n";}if(FAILED(h)){dml.Reset();h=load<Create>(dll,"DMLCreateDevice")(dev.Get(),DML_CREATE_DEVICE_FLAG_NONE,IID_PPV_ARGS(&dml));std::cout<<"D1DML_CREATE_HRESULT="<<uint32_t(h)<<"\n";}HR(h);HR(dml->CreateCommandRecorder(IID_PPV_ARGS(&rec)));}
 void start(){HR(ca->Reset());HR(cmd->Reset(ca.Get(),nullptr));}
 void end(){HR(cmd->Close());ID3D12CommandList* lists[]={cmd.Get()};q->ExecuteCommandLists(1,lists);HR(q->Signal(fence.Get(),++tick));HR(fence->SetEventOnCompletion(tick,event.h));if(WaitForSingleObject(event.h,60000)!=WAIT_OBJECT_0)throw std::runtime_error("GPU fence timeout");HR(dev->GetDeviceRemovedReason());}
 ComPtr<ID3D12Resource> buffer(UINT64 bytes,D3D12_HEAP_TYPE heap,D3D12_RESOURCE_STATES state){
  ComPtr<ID3D12Resource> r;if(!bytes)return r;D3D12_HEAP_PROPERTIES h{};h.Type=heap;h.CreationNodeMask=1;h.VisibleNodeMask=1;D3D12_RESOURCE_DESC d{};d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;d.Width=bytes;d.Height=1;d.DepthOrArraySize=1;d.MipLevels=1;d.SampleDesc.Count=1;d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;d.Flags=heap==D3D12_HEAP_TYPE_DEFAULT?D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS:D3D12_RESOURCE_FLAG_NONE;HR(dev->CreateCommittedResource(&h,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&r)));return r;
 }
 void transition(ID3D12Resource*r,D3D12_RESOURCE_STATES a,D3D12_RESOURCE_STATES b){D3D12_RESOURCE_BARRIER t{};t.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;t.Transition.pResource=r;t.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;t.Transition.StateBefore=a;t.Transition.StateAfter=b;cmd->ResourceBarrier(1,&t);}
 void uav(){D3D12_RESOURCE_BARRIER t{};t.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;cmd->ResourceBarrier(1,&t);}
 void test(Case c){
  UINT m=c.n,k=c.k,n=c.op==0?c.n:1;Tensor ta(m,k),tb(k,n),to(m,n);DML_GEMM_OPERATOR_DESC g{};g.ATensor=&ta.t;g.BTensor=&tb.t;g.OutputTensor=&to.t;g.TransA=DML_MATRIX_TRANSFORM_NONE;g.TransB=DML_MATRIX_TRANSFORM_NONE;g.Alpha=1;g.Beta=0;
  DML_OPERATOR_DESC od{DML_OPERATOR_GEMM,&g};ComPtr<IDMLOperator> op;HR(dml->CreateOperator(&od,IID_PPV_ARGS(&op)));ComPtr<IDMLCompiledOperator> co;HR(dml->CompileOperator(op.Get(),DML_EXECUTION_FLAG_NONE,IID_PPV_ARGS(&co)));IDMLCompiledOperator* ops[]={co.Get()};ComPtr<IDMLOperatorInitializer> init;HR(dml->CreateOperatorInitializer(1,ops,IID_PPV_ARGS(&init)));
  auto ip=init->GetBindingProperties(),cp=co->GetBindingProperties();D3D12_DESCRIPTOR_HEAP_DESC hd{};hd.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;hd.NumDescriptors=std::max(1u,std::max(ip.RequiredDescriptorCount,cp.RequiredDescriptorCount));hd.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;ComPtr<ID3D12DescriptorHeap> heap;HR(dev->CreateDescriptorHeap(&hd,IID_PPV_ARGS(&heap)));
  auto persistent=buffer(cp.PersistentResourceSize,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);auto temp=buffer(std::max(ip.TemporaryResourceSize,cp.TemporaryResourceSize),D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto tabledesc=[&](IDMLDispatchable* dispatch){DML_BINDING_TABLE_DESC d{};d.Dispatchable=dispatch;d.CPUDescriptorHandle=heap->GetCPUDescriptorHandleForHeapStart();d.GPUDescriptorHandle=heap->GetGPUDescriptorHandleForHeapStart();d.SizeInDescriptors=hd.NumDescriptors;return d;};
  auto td=tabledesc(init.Get());ComPtr<IDMLBindingTable> table;HR(dml->CreateBindingTable(&td,IID_PPV_ARGS(&table)));
  DML_BUFFER_BINDING persistentB{persistent.Get(),0,cp.PersistentResourceSize};DML_BINDING_DESC persistDesc{persistent?DML_BINDING_TYPE_BUFFER:DML_BINDING_TYPE_NONE,persistent?&persistentB:nullptr};DML_BUFFER_BINDING initTemp{temp.Get(),0,ip.TemporaryResourceSize};DML_BINDING_DESC it{DML_BINDING_TYPE_BUFFER,&initTemp};if(ip.TemporaryResourceSize)table->BindTemporaryResource(&it);table->BindOutputs(1,&persistDesc);
  start();ID3D12DescriptorHeap* heaps[]={heap.Get()};cmd->SetDescriptorHeaps(1,heaps);rec->RecordDispatch(cmd.Get(),init.Get(),table.Get());uav();end();
  std::vector<float>a(c.na),b(c.nb),o(c.nc),ref(c.nc);for(size_t i=0;i<a.size();i++)a[i]=val(i);for(size_t i=0;i<b.size();i++)b[i]=val(i+7);cpu(c,a,b,ref);
  UINT64 as=a.size()*4,bs=b.size()*4,cs=o.size()*4;auto A=buffer(as,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST),B=buffer(bs,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST),C=buffer(cs,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto U=buffer(as+bs,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ),R=buffer(cs,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
  void* up=nullptr;D3D12_RANGE zero{0,0};HR(U->Map(0,&zero,&up));void* read=nullptr;D3D12_RANGE rr{0,SIZE_T(cs)};HR(R->Map(0,&rr,&read));
  td=tabledesc(co.Get());HR(table->Reset(&td));DML_BUFFER_BINDING execTemp{temp.Get(),0,cp.TemporaryResourceSize};DML_BINDING_DESC et{DML_BINDING_TYPE_BUFFER,&execTemp};if(cp.TemporaryResourceSize)table->BindTemporaryResource(&et);if(persistent)table->BindPersistentResource(&persistDesc);
  DML_BUFFER_BINDING ab{A.Get(),0,as},bb{B.Get(),0,bs},cb{C.Get(),0,cs};DML_BINDING_DESC inputs[]={{DML_BINDING_TYPE_BUFFER,&ab},{DML_BINDING_TYPE_BUFFER,&bb},{DML_BINDING_TYPE_NONE,nullptr}};DML_BINDING_DESC output{DML_BINDING_TYPE_BUFFER,&cb};table->BindInputs(3,inputs);table->BindOutputs(1,&output);
  std::vector<double> t,w,r;
  for(int j=0;j<4;j++){
   double ws=seconds([&]{std::memcpy(up,a.data(),as);std::memcpy(static_cast<char*>(up)+as,b.data(),bs);start();if(j){transition(A.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_DEST);transition(B.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_DEST);}cmd->CopyBufferRegion(A.Get(),0,U.Get(),0,as);cmd->CopyBufferRegion(B.Get(),0,U.Get(),as,bs);transition(A.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);transition(B.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);end();});
   start();cmd->SetDescriptorHeaps(1,heaps);rec->RecordDispatch(cmd.Get(),co.Get(),table.Get());uav();double s=seconds([&]{end();});
   double rs=seconds([&]{start();transition(C.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);cmd->CopyBufferRegion(R.Get(),0,C.Get(),0,cs);transition(C.Get(),D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);end();std::memcpy(o.data(),read,cs);});validate(o,ref);std::cout<<"\n";if(j){t.push_back(s);w.push_back(ws);r.push_back(rs);}
  }
  U->Unmap(0,nullptr);R->Unmap(0,&zero);report(c,"directml_fp32",t);std::cout<<" h2d_seconds="<<med(w)<<" d2h_seconds="<<med(r)<<" explicit_gpu_bytes="<<(as+bs+cs+cp.PersistentResourceSize+std::max(ip.TemporaryResourceSize,cp.TemporaryResourceSize))<<"\n";
 }
};
int main(int argc,char**argv){try{if(argc!=2&&argc!=3)throw std::runtime_error("expected vendor ID and optional isolated DLL path");std::cout<<std::setprecision(9);UINT vendor=std::stoul(argv[1]);struct Local{HMODULE h{};~Local(){if(h)FreeLibrary(h);}}local;if(argc==3)local.h=LoadLibraryExW(std::filesystem::absolute(argv[2]).c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);else local.h=LoadLibraryExW(L"DirectML.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);HMODULE dll=local.h;if(!dll)throw std::runtime_error("DirectML unavailable error="+std::to_string(GetLastError()));wchar_t path[32768]{};if(!GetModuleFileNameW(dll,path,32768))throw std::runtime_error("module path");std::wcout<<L"D1DML_RUNTIME="<<path<<L"\n";if(argc==3&&!std::filesystem::equivalent(std::filesystem::absolute(argv[2]),path))throw std::runtime_error("isolated DLL path mismatch");Engine e;e.init(vendor);e.initDML(dll);std::vector<Case> shapes={{"gemm256",0,256,256,65536,65536,65536,2.*256*256*256},{"gemm1024",0,1024,1024,1048576,1048576,1048576,2.*1024*1024*1024},{"gemv1024x896",1,1024,896,1024*896,896,1024,2.*1024*896},{"gemv4864x896",1,4864,896,4864*896,896,4864,2.*4864*896}};for(auto c:shapes)e.test(c);std::cout<<"D1_DIRECTML_PASS vendor="<<vendor<<"\n";return 0;}catch(const std::exception& e){std::cerr<<"D1_DIRECTML_ERROR "<<e.what()<<"\n";return 1;}}
