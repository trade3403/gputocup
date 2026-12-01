#include "d1_model_index.hpp"
#include <iostream>
#include <iomanip>
#include <array>
// Streams every actual tensor, tests finite full FP32 values, does not claim inference.
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("usage: d1-model-verify index model");
 D1ModelIndex m(argv[1],argv[2]);uint64_t readbytes=0;size_t count=0;
 std::vector<float> block(2*1024*1024);
 for(const auto& x:m.tensors){uint64_t left=x.second.bytes;m.data.clear();m.data.seekg(std::streamoff(x.second.offset));while(left){size_t n=size_t(std::min<uint64_t>(left,block.size()*sizeof(float)));if(!m.data.read(reinterpret_cast<char*>(block.data()),std::streamsize(n)))throw std::runtime_error("tensor read "+x.first);for(size_t i=0;i<n/sizeof(float);++i)if(!std::isfinite(block[i]))throw std::runtime_error("nonfinite tensor "+x.first);left-=n;readbytes+=n;}++count;}
 if(readbytes!=m.weights)throw std::runtime_error("read bytes");
 std::cout<<"D1_NATIVE_MODEL_LOAD_PASS hidden="<<m.D<<" ffn="<<m.Ffn<<" layers="<<m.L<<" heads="<<m.H<<" kv_heads="<<m.K<<" head_dim="<<m.A<<" vocab="<<m.V<<" tied="<<m.tied<<" tensors="<<count<<" fp32_bytes="<<readbytes<<" kv4096_bytes="<<m.kv_bytes(4096)<<"\n";
 return 0;
 }catch(const std::exception&e){std::cerr<<"D1_NATIVE_MODEL_ERROR "<<e.what()<<"\n";return 1;}}
