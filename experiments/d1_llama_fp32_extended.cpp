// llama.cpp b5092 public C API benchmark, identical fixed Qwen fixture.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"psapi.lib")
#include "llama.h"
#include "d1_extended_bench.hpp"
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using V=std::vector<float>;constexpr int N=151936;
template<class T>T sym(HMODULE h,const char*n){auto p=reinterpret_cast<T>(GetProcAddress(h,n));if(!p)throw std::runtime_error(std::string("missing ")+n);return p;}
struct Audit{decltype(&ggml_backend_buffer_name) name;decltype(&ggml_backend_buffer_is_host) host;std::map<std::string,size_t> nodes;size_t nonfp32=0,cpu_arithmetic=0;};
bool audit_cb(ggml_tensor*t,bool ask,void* user){if(ask)return true;auto&a=*static_cast<Audit*>(user);if(!t->buffer)return true;std::string b=a.name(t->buffer);++a.nodes[b+" type="+std::to_string(int(t->type))+" op="+std::to_string(int(t->op))];if(a.host(t->buffer)&&t->type==GGML_TYPE_F32&&t->op!=GGML_OP_NONE&&t->op!=GGML_OP_VIEW&&t->op!=GGML_OP_RESHAPE&&t->op!=GGML_OP_PERMUTE&&t->op!=GGML_OP_TRANSPOSE&&t->op!=GGML_OP_CPY&&t->op!=GGML_OP_CONT)++a.cpu_arithmetic;if(t->type!=GGML_TYPE_F32&&t->type!=GGML_TYPE_I32&&t->type!=GGML_TYPE_I64&&t->type!=GGML_TYPE_I8&&t->type!=GGML_TYPE_I16)++a.nonfp32;return true;}
V ref(int i){V v(N);std::ifstream f("results/qwen/ref"+std::to_string(i)+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),N*4)||f.peek()!=EOF)throw std::runtime_error("reference");return v;}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("usage: d1-llama runtime_dir model.gguf trace_dir");
 std::cout<<std::unitbuf<<std::setprecision(10);SetEnvironmentVariableA("NVIDIA_TF32_OVERRIDE","0");_putenv_s("NVIDIA_TF32_OVERRIDE","0");
 auto dir=std::filesystem::absolute(argv[1]);if(!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)||!AddDllDirectory(dir.c_str()))throw std::runtime_error("DLL search");
 auto l=LoadLibraryExW((dir/L"llama.dll").c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
 if(!l)throw std::runtime_error("llama.dll load "+std::to_string(GetLastError()));
 auto g=GetModuleHandleW(L"ggml.dll");auto base=GetModuleHandleW(L"ggml-base.dll");if(!g)throw std::runtime_error("ggml.dll");
#define L(n) auto n=sym<decltype(&::n)>(l,#n)
#define G(n) auto n=sym<decltype(&::n)>(GetProcAddress(g,#n)?g:base,#n)
 L(llama_backend_init);L(llama_backend_free);L(llama_model_default_params);L(llama_context_default_params);L(llama_model_load_from_file);L(llama_model_free);L(llama_init_from_model);L(llama_free);L(llama_model_get_vocab);L(llama_vocab_n_tokens);L(llama_model_n_layer);L(llama_batch_get_one);L(llama_decode);L(llama_synchronize);L(llama_get_logits_ith);L(llama_kv_self_clear);
 G(ggml_backend_load_all_from_path);G(ggml_backend_dev_count);G(ggml_backend_dev_get);G(ggml_backend_dev_name);G(ggml_backend_dev_buffer_type);G(ggml_backend_buffer_name);G(ggml_backend_buffer_is_host);
 ggml_backend_load_all_from_path(dir.string().c_str());llama_backend_init();
 ggml_backend_dev_t cuda=nullptr;for(size_t i=0;i<ggml_backend_dev_count();i++){auto d=ggml_backend_dev_get(i);std::string name=ggml_backend_dev_name(d);std::cout<<"D1_LLAMA_DEVICE "<<name<<"\n";if(name=="CUDA0")cuda=d;}
 if(!cuda)throw std::runtime_error("CUDA0 absent");
 ggml_backend_dev_t devices[]={cuda,nullptr};llama_model_tensor_buft_override overrides[]={{"token_embd.weight",ggml_backend_dev_buffer_type(cuda)},{nullptr,nullptr}};
 auto mp=llama_model_default_params();mp.devices=devices;mp.tensor_buft_overrides=overrides;mp.n_gpu_layers=99;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.use_mmap=false;
 auto model=llama_model_load_from_file(argv[2],mp);if(!model)throw std::runtime_error("model load");if(llama_model_n_layer(model)!=24||llama_vocab_n_tokens(llama_model_get_vocab(model))!=N)throw std::runtime_error("model shape");
 std::ifstream f("results/qwen/tokens.txt");std::vector<llama_token> ids;int id;while(f>>id){if(id<0||id>=N)throw std::runtime_error("token id");ids.push_back(id);}if(ids.size()<=5||ids.size()>64)throw std::runtime_error("fixture length");int prompt=int(ids.size())-5;
 std::vector<V> refs;for(int i=0;i<5;i++)refs.push_back(ref(i));
 auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=512;cp.n_ubatch=512;cp.n_seq_max=1;cp.n_threads=12;cp.n_threads_batch=12;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.offload_kqv=true;cp.flash_attn=false;
 Audit a{ggml_backend_buffer_name,ggml_backend_buffer_is_host};
 auto run=[&](llama_context* ctx,int j){llama_kv_self_clear(ctx);double total=0,prefill=0,err=0;for(int step=0;step<5;step++){int t=step?1:prompt,pos=step?prompt+step-1:0;auto start=std::chrono::steady_clock::now();auto batch=llama_batch_get_one(ids.data()+pos,t);if(llama_decode(ctx,batch)!=0)throw std::runtime_error("decode");llama_synchronize(ctx);auto p=llama_get_logits_ith(ctx,-1);if(!p)throw std::runtime_error("logits");V y(p,p+N);double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)total+=elapsed;else prefill=elapsed;double e=0;for(int i=0;i<N;i++){if(!std::isfinite(y[i]))throw std::runtime_error("nonfinite logits");e=std::max(e,std::abs(double(y[i])-refs[step][i]));}int tok=int(std::max_element(y.begin(),y.end())-y.begin());std::cout<<"D1_LLAMA_STEP trial="<<j<<" step="<<step<<" seconds="<<elapsed<<" max_abs="<<e<<" token="<<tok<<" expected="<<ids[prompt+step]<<"\n";if(e>.001||tok!=ids[prompt+step])throw std::runtime_error("llama logits/token mismatch");err=std::max(err,e);}return std::vector<double>{4/total,prefill,err};};
 cp.cb_eval=audit_cb;cp.cb_eval_user_data=&a;auto ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("audit context");run(ctx,-1);llama_free(ctx);
 for(auto& x:a.nodes)std::cout<<"D1_LLAMA_GRAPH_BUFFER "<<x.first<<" nodes="<<x.second<<"\n";
 std::cout<<"D1_LLAMA_CPU_F32_ARITHMETIC_NODES="<<a.cpu_arithmetic<<"\n";std::cout<<"D1_LLAMA_GRAPH_NON_FP32="<<a.nonfp32<<"\n";if(a.nodes.empty()||a.nonfp32)throw std::runtime_error("graph precision audit");
 cp.cb_eval=nullptr;cp.cb_eval_user_data=nullptr;ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("timed context");std::vector<double> rates,prefills;double maxerr=0;
 for(int j=0;j<4;j++){auto z=run(ctx,j);std::cout<<"D1_LLAMA_TRIAL trial="<<j<<" matched_tokens=5 decode_tok_s="<<z[0]<<" prefill_s="<<z[1]<<" max_abs="<<z[2]<<"\n";if(j){rates.push_back(z[0]);prefills.push_back(z[1]);}maxerr=std::max(maxerr,z[2]);}
 std::sort(rates.begin(),rates.end());std::sort(prefills.begin(),prefills.end());PROCESS_MEMORY_COUNTERS pm{};pm.cb=sizeof(pm);if(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))std::cout<<"D1_LLAMA_PEAK_RSS_BYTES="<<pm.PeakWorkingSetSize<<"\n";
 d1_long(argv[3],true,ids,N,[&]{llama_kv_self_clear(ctx);},[&](int* tokens,int t,int){auto batch=llama_batch_get_one(tokens,t);if(llama_decode(ctx,batch)!=0)throw std::runtime_error("long decode");llama_synchronize(ctx);auto p=llama_get_logits_ith(ctx,-1);if(!p)throw std::runtime_error("long logits");return V(p,p+N);});
 llama_free(ctx);llama_model_free(model);llama_backend_free();std::cout<<"D1_LLAMA_PASS matched_tokens=5 max_abs="<<maxerr<<" median_decode_tok_s="<<rates[1]<<" median_prefill_s="<<prefills[1]<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<"D1_LLAMA_ERROR "<<e.what()<<"\n";return 1;}}
