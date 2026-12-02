// D1.5b: generic Qwen 1.5B CPU vs hybrid FP32 baseline, pinned llama.cpp b5092.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#include "llama.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using V=std::vector<float>;
template<class T>T sym(HMODULE h,const char*n){auto p=reinterpret_cast<T>(GetProcAddress(h,n));if(!p)throw std::runtime_error(std::string("missing ")+n);return p;}
struct Audit{decltype(&ggml_backend_buffer_name) name;decltype(&ggml_backend_buffer_is_host) host;size_t gpu=0,cpu=0,nonfp32=0;};
bool audit_cb(ggml_tensor*t,bool ask,void* user){if(ask)return true;auto&a=*static_cast<Audit*>(user);if(!t->buffer)return true;bool h=a.host(t->buffer);if(t->type==GGML_TYPE_F32&&t->op!=GGML_OP_NONE&&t->op!=GGML_OP_VIEW&&t->op!=GGML_OP_RESHAPE&&t->op!=GGML_OP_PERMUTE&&t->op!=GGML_OP_TRANSPOSE&&t->op!=GGML_OP_CPY&&t->op!=GGML_OP_CONT){if(h)++a.cpu;else ++a.gpu;}if(t->type!=GGML_TYPE_F32&&t->type!=GGML_TYPE_I32&&t->type!=GGML_TYPE_I64&&t->type!=GGML_TYPE_I8&&t->type!=GGML_TYPE_I16)++a.nonfp32;return true;}
int main(int argc,char**argv){try{
 if(argc!=5)throw std::runtime_error("usage: d1-baseline runtime model trace-dir gpu-layers");
 int layers=std::stoi(argv[4]);if(layers!=0&&layers!=18)throw std::runtime_error("baseline layers");
 std::string mode=layers?"hybrid":"cpu";constexpr int N=151936;
 std::cout<<std::unitbuf<<std::setprecision(10);SetEnvironmentVariableA("NVIDIA_TF32_OVERRIDE","0");_putenv_s("NVIDIA_TF32_OVERRIDE","0");
 auto dir=std::filesystem::absolute(argv[1]);if(!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)||!AddDllDirectory(dir.c_str()))throw std::runtime_error("DLL search");
 auto l=LoadLibraryExW((dir/L"llama.dll").c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
 if(!l)throw std::runtime_error("llama.dll");auto g=GetModuleHandleW(L"ggml.dll");auto base=GetModuleHandleW(L"ggml-base.dll");if(!g||!base)throw std::runtime_error("ggml");
#define L(n) auto n=sym<decltype(&::n)>(l,#n)
#define G(n) auto n=sym<decltype(&::n)>(GetProcAddress(g,#n)?g:base,#n)
 L(llama_backend_init);L(llama_backend_free);L(llama_model_default_params);L(llama_context_default_params);L(llama_model_load_from_file);L(llama_model_free);L(llama_init_from_model);L(llama_free);L(llama_model_get_vocab);L(llama_vocab_n_tokens);L(llama_model_n_layer);L(llama_batch_get_one);L(llama_decode);L(llama_synchronize);L(llama_get_logits_ith);L(llama_kv_self_clear);L(llama_tokenize);
 G(ggml_backend_load_all_from_path);G(ggml_backend_dev_count);G(ggml_backend_dev_get);G(ggml_backend_dev_name);G(ggml_backend_buffer_name);G(ggml_backend_buffer_is_host);
 ggml_backend_load_all_from_path(dir.string().c_str());llama_backend_init();
 ggml_backend_dev_t cuda=nullptr;for(size_t i=0;i<ggml_backend_dev_count();i++){auto d=ggml_backend_dev_get(i);if(std::string(ggml_backend_dev_name(d))=="CUDA0")cuda=d;}
 if(!cuda)throw std::runtime_error("CUDA absent");
 // An explicit empty, null-terminated device list disables GPU compute for CPU baseline.
 // The pinned llama.cpp rejects SPLIT_MODE_NONE with zero devices, so use LAYER there.
 ggml_backend_dev_t devices[]={cuda,nullptr};ggml_backend_dev_t cpu_only[]={nullptr};auto mp=llama_model_default_params();mp.devices=layers?devices:cpu_only;mp.n_gpu_layers=layers;mp.split_mode=layers?LLAMA_SPLIT_MODE_NONE:LLAMA_SPLIT_MODE_LAYER;mp.main_gpu=0;mp.use_mmap=true;
 std::cout<<"D1_1P5B_DEVICE_POLICY mode="<<mode<<" gpu_devices="<<(layers?1:0)<<" gpu_layers="<<layers<<"\n";
 auto model=llama_model_load_from_file(argv[2],mp);if(!model)throw std::runtime_error("model load");
 auto vocab=llama_model_get_vocab(model);if(llama_model_n_layer(model)!=28||llama_vocab_n_tokens(vocab)!=N)throw std::runtime_error("shape");
 const std::string prompt="Explain how a distributed CPU and GPU inference engine can preserve numerical precision while reducing memory traffic. Discuss the role of memory bandwidth and parallel computation.";
 std::vector<llama_token> ids(256);int n=llama_tokenize(vocab,prompt.data(),int(prompt.size()),ids.data(),int(ids.size()),false,false);if(n<=0)throw std::runtime_error("tokenize");ids.resize(n);
 auto cp=llama_context_default_params();cp.n_ctx=4096;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;cp.n_threads=12;cp.n_threads_batch=12;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.offload_kqv=layers!=0;cp.flash_attn=false;
 auto root=std::filesystem::path(argv[3]);std::filesystem::create_directories(root);
 auto ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("context");
 auto forward=[&](llama_context*c,llama_token*t,int len){auto batch=llama_batch_get_one(t,len);if(llama_decode(c,batch)!=0)throw std::runtime_error("decode");llama_synchronize(c);auto p=llama_get_logits_ith(c,-1);if(!p)throw std::runtime_error("logits");return V(p,p+N);};
 // Full CPU logits and greedy ids for an identical 16-token continuation.
 std::vector<int> prefix(32);for(size_t i=0;i<prefix.size();i++)prefix[i]=ids[i%ids.size()];
 auto shortfile=root/"cpu-reference.bin";std::ofstream out;std::ifstream in;
 if(!layers){out.open(shortfile,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("reference write");}else{in.open(shortfile,std::ios::binary);if(!in)throw std::runtime_error("reference read");}
 llama_token next=0;double maxerr=0;llama_kv_self_clear(ctx);
 for(int step=0;step<=16;step++){auto y=forward(ctx,step?&next:prefix.data(),step?1:32);for(float f:y)if(!std::isfinite(f))throw std::runtime_error("nonfinite");
  int tok=int(std::max_element(y.begin(),y.end())-y.begin());
  if(!layers){out.write(reinterpret_cast<char*>(&tok),4);out.write(reinterpret_cast<char*>(y.data()),N*4);if(!out)throw std::runtime_error("ref write");}
  else{int refid;V ref(N);if(!in.read(reinterpret_cast<char*>(&refid),4)||!in.read(reinterpret_cast<char*>(ref.data()),N*4))throw std::runtime_error("ref read");for(int j=0;j<N;j++){if(!std::isfinite(ref[j]))throw std::runtime_error("ref finite");maxerr=std::max(maxerr,std::abs(double(y[j])-ref[j]));}if(tok!=refid||maxerr>.001){std::cout<<"D1_1P5B_MISMATCH step="<<step<<" max_abs="<<maxerr<<" token="<<tok<<" expected="<<refid<<"\n";throw std::runtime_error("full logits mismatch");}}
  next=tok;
 }
 if(out.is_open()){out.flush();if(!out)throw std::runtime_error("ref flush");out.close();}if(in.is_open()&&in.peek()!=EOF)throw std::runtime_error("ref trailing");
 std::cout<<"D1_1P5B_SHORT_PASS mode="<<mode<<" matched=17 max_abs="<<maxerr<<"\n";llama_free(ctx);
 Audit audit{ggml_backend_buffer_name,ggml_backend_buffer_is_host};cp.cb_eval=audit_cb;cp.cb_eval_user_data=&audit;ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("audit context");
 auto y=forward(ctx,prefix.data(),32);llama_free(ctx);
 std::cout<<"D1_1P5B_GRAPH mode="<<mode<<" cpu_f32="<<audit.cpu<<" gpu_f32="<<audit.gpu<<" nonfp32="<<audit.nonfp32<<"\n";
 if(audit.nonfp32||!audit.cpu||(layers&&!audit.gpu)||(!layers&&audit.gpu))throw std::runtime_error("graph audit");
 cp.cb_eval=nullptr;cp.cb_eval_user_data=nullptr;ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("timed context");
 // 32 + 128 decode, one warmup + three timed trials. CPU trace is independent of hybrid run.
 auto file=root/"long-reference-4064.bin";std::map<int,std::vector<double>> rates;std::vector<double> pre;double overall=0;
 for(int trial=0;trial<4;trial++){
  bool write=!layers&&trial==0;std::ofstream wr;std::ifstream rd;
  if(write){wr.open(file,std::ios::binary|std::ios::trunc);if(!wr)throw std::runtime_error("long trace write");}else{rd.open(file,std::ios::binary);if(!rd)throw std::runtime_error("long trace read");}
  llama_kv_self_clear(ctx);next=0;double sum=0,prefill=0,err=0;
  for(int step=0;step<=4064;step++){
   auto t=std::chrono::steady_clock::now();auto z=forward(ctx,step?&next:prefix.data(),step?1:32);double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
   if(step)sum+=elapsed;else prefill=elapsed;for(float f:z)if(!std::isfinite(f))throw std::runtime_error("long nonfinite");
   int tok=int(std::max_element(z.begin(),z.end())-z.begin());
   if(write){wr.write(reinterpret_cast<char*>(&tok),4);wr.write(reinterpret_cast<char*>(z.data()),N*4);if(!wr)throw std::runtime_error("long write");}
   else{int rid;V ref(N);if(!rd.read(reinterpret_cast<char*>(&rid),4)||!rd.read(reinterpret_cast<char*>(ref.data()),N*4))throw std::runtime_error("long read");for(int j=0;j<N;j++){if(!std::isfinite(ref[j]))throw std::runtime_error("ref nonfinite");err=std::max(err,std::abs(double(z[j])-ref[j]));}if(tok!=rid||err>.001){std::cout<<"D1_1P5B_LONG_MISMATCH mode="<<mode<<" trial="<<trial<<" step="<<step<<" max_abs="<<err<<" token="<<tok<<" expected="<<rid<<"\n";throw std::runtime_error("long logits mismatch");}}
   next=tok;
   if(step==256||step==512||step==1024||step==2048||step==4064){if(trial)rates[step].push_back(step/sum);std::cout<<"D1_LONG1024_TRIAL mode="<<mode<<" trial="<<trial<<" decode="<<step<<" matched="<<step+1<<" tok_s="<<step/sum<<" prefill_s="<<prefill<<" max_abs="<<err<<"\n";}
  }
  if(write){wr.flush();if(!wr)throw std::runtime_error("trace flush");wr.close();}else if(rd.peek()!=EOF)throw std::runtime_error("trace trailing");
  if(trial)pre.push_back(prefill);overall=std::max(overall,err);
 }
 std::sort(pre.begin(),pre.end());PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1_1P5B_RSS mode="<<mode<<" peak_bytes="<<pm.PeakWorkingSetSize<<"\n";
 for(int d:{256,512,1024,2048,4064}){auto&r=rates[d];if(r.size()!=3)throw std::runtime_error("trial count");std::sort(r.begin(),r.end());std::cout<<"D1_LONG1024_PASS mode="<<mode<<" ctx=4096 prompt=32 decode="<<d<<" matched="<<d+1<<" median_tok_s="<<r[1]<<" median_prefill_s="<<pre[1]<<" max_abs="<<overall<<"\n";}
 llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
 }catch(const std::exception&e){std::cerr<<"D1_1P5B_ERROR "<<e.what()<<"\n";return 1;}}
