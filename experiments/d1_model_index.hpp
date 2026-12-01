#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
// Read a verified, unquantized Qwen GGUF using an explicit shape and byte index.
// The deployment layer must verify both GGUF and index SHA256 before opening.
struct D1ModelIndex {
 using U=uint64_t;using F=std::vector<float>;
 struct Tensor{U offset,bytes;std::vector<U> dims;};
 int D=0,Ffn=0,L=0,H=0,K=0,A=0,V=0,context=0,tied=0;double theta=0,eps=0;
 std::map<std::string,Tensor> tensors;U weights=0,file_bytes=0;std::ifstream data;
 static void check(bool b,const std::string& msg){if(!b)throw std::runtime_error(msg);}
 static U mul(U a,U b){check(!a||b<=std::numeric_limits<U>::max()/a,"integer overflow");return a*b;}
 void expect(const std::string& name,std::initializer_list<U> dims){auto it=tensors.find(name);check(it!=tensors.end()&&it->second.dims==std::vector<U>(dims),"shape mismatch "+name);}
 D1ModelIndex(const std::filesystem::path& idx,const std::filesystem::path& model):data(model,std::ios::binary){
  check(bool(data),"model open");file_bytes=std::filesystem::file_size(model);std::ifstream f(idx);std::string magic;
  check(bool(f>>magic)&&magic=="D1FP32INDEX1","index magic");
  check(bool(f>>D>>Ffn>>L>>H>>K>>A>>V>>tied>>theta>>eps>>context),"model configuration");
  check(D>0&&D<=262144&&Ffn>0&&Ffn<=262144&&L>0&&L<=512&&H>0&&H<=1024&&K>0&&K<=H&&D%H==0&&H%K==0&&A==D/H&&A%2==0&&V>0&&V<=262144&&(tied==0||tied==1)&&std::isfinite(theta)&&theta>0&&std::isfinite(eps)&&eps>0&&eps<1&&context>=4096,"invalid dimensions");
  size_t count=0;check(bool(f>>count)&&count==size_t(12*L+2+(tied?0:1)),"tensor count");
  std::vector<std::pair<U,U>> ranges;
  for(size_t i=0;i<count;i++){
   std::string n;Tensor t{};unsigned rank=0;check(bool(f>>n>>t.offset>>t.bytes>>rank)&&rank>=1&&rank<=2,"tensor index");
   U size=4;for(unsigned j=0;j<rank;j++){U x=0;check(bool(f>>x)&&x>0&&x<=262144,"tensor dimension");t.dims.push_back(x);size=mul(size,x);}
   check(size==t.bytes&&t.offset%32==0&&t.offset<=file_bytes&&t.bytes<=file_bytes-t.offset,"tensor byte range");
   check(tensors.emplace(n,t).second,"duplicate tensor");ranges.emplace_back(t.offset,t.offset+t.bytes);check(weights<=std::numeric_limits<U>::max()-t.bytes,"weight overflow");weights+=t.bytes;
  }
  check(!(f>>magic),"index trailing data");
  std::sort(ranges.begin(),ranges.end());for(size_t i=1;i<ranges.size();i++)check(ranges[i].first==(ranges[i-1].second+31)/32*32,"tensor range gap or overlap");
  check(file_bytes==(ranges.back().second+31)/32*32,"tensor file extent");
  char hdr[4]{};check(bool(data.read(hdr,4))&&std::string(hdr,4)=="GGUF","GGUF magic");
  U d=D,v=V,k=U(K)*A,ff=Ffn;
  expect("model.embed_tokens.weight",{v,d});expect("model.norm.weight",{d});if(!tied)expect("lm_head.weight",{v,d});
  for(int i=0;i<L;i++){
   auto p="model.layers."+std::to_string(i)+".";
   expect(p+"input_layernorm.weight",{d});expect(p+"post_attention_layernorm.weight",{d});expect(p+"self_attn.q_proj.weight",{d,d});expect(p+"self_attn.k_proj.weight",{k,d});expect(p+"self_attn.v_proj.weight",{k,d});expect(p+"self_attn.o_proj.weight",{d,d});expect(p+"self_attn.q_proj.bias",{d});expect(p+"self_attn.k_proj.bias",{k});expect(p+"self_attn.v_proj.bias",{k});expect(p+"mlp.gate_proj.weight",{ff,d});expect(p+"mlp.up_proj.weight",{ff,d});expect(p+"mlp.down_proj.weight",{d,ff});
  }
 }
 F read(const std::string& name){const auto&t=tensors.at(name);F x(size_t(t.bytes/4));data.clear();data.seekg(std::streamoff(t.offset));check(bool(data.read(reinterpret_cast<char*>(x.data()),std::streamsize(t.bytes))),"tensor read "+name);return x;}
 U layer_bytes(int i)const{std::string p="model.layers."+std::to_string(i)+".";U n=0;for(const auto& x:tensors)if(x.first.compare(0,p.size(),p)==0)n+=x.second.bytes;return n;}
 U kv_bytes(int ctx)const{check(ctx>0&&ctx<=context,"context");return mul(mul(mul(U(2)*L*K,A),ctx),4);}
};
