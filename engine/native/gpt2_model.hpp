#pragma once
#include "gpt2_cache.hpp"
#include <array>
namespace cpu_native {
struct GPT2Model {
 static constexpr size_t d=768,vocab=50257;
 std::vector<float> embedding,position;
 std::array<GPT2Block,12> layers;
 Linear final_norm;
};
class GPT2Session {
 const GPT2Model& model;
 std::vector<KVCache> caches;
 size_t pos=0;
public:
 GPT2Session(const GPT2Model& m,size_t capacity):model(m){
 caches.reserve(12);for(int i=0;i<12;++i)caches.emplace_back(capacity);
 if(m.embedding.size()!=GPT2Model::vocab*768||m.position.size()!=1024*768||m.final_norm.w.size()!=768||m.final_norm.b.size()!=768)throw std::invalid_argument("model shape");
 }
 void reset(){for(auto& c:caches)c.reset();pos=0;}
 std::vector<float> forward(const std::vector<int>& ids,Backend b){
 constexpr size_t d=768;size_t t=ids.size();
 if(!t||t>caches[0].capacity-pos)throw std::invalid_argument("context");
 for(int id:ids)if(id<0||size_t(id)>=GPT2Model::vocab)throw std::invalid_argument("token");
 std::vector<float> x(t*d);
 for(size_t i=0;i<t;++i)for(size_t j=0;j<d;++j)x[i*d+j]=model.embedding[size_t(ids[i])*d+j]+model.position[(pos+i)*d+j];
 try{
 for(size_t i=0;i<12;++i)x=gpt2_cached(x,model.layers[i],t,b,caches[i]);
 std::vector<float> last(x.end()-d,x.end());last=norm(last,model.final_norm,1);
 std::vector<float> logits(GPT2Model::vocab);
 backend_matmul({1,GPT2Model::vocab,d},last.data(),model.embedding.data(),logits.data(),b);
 pos+=t;return logits;
 }catch(...){for(auto& c:caches)c.used=pos;throw;}
 }
};
}
