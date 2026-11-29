#pragma once
#include "gpt2_block.hpp"
namespace cpu_native {
class KVCache {
public:
 const size_t capacity;
 size_t used=0;
 std::vector<float> k,v;
 explicit KVCache(size_t cap):capacity(cap){
 if(!cap||cap>1024)throw std::invalid_argument("cache capacity");
 k.resize(cap*768);v.resize(cap*768);
 }
 void reset(){used=0;}
};
inline Backend candidate_backend(size_t tokens){return tokens==1?Backend::strict:Backend::openblas;}
inline std::vector<float> gpt2_cached(const std::vector<float>& x,const GPT2Block& p,size_t t,Backend b,KVCache& cache){
 constexpr size_t d=768,h=12,hd=64;
 if(!t||t>cache.capacity-cache.used||x.size()!=t*d)throw std::invalid_argument("sequence");
 auto check=[](const Linear& l,size_t w,size_t bias){if(l.w.size()!=w||l.b.size()!=bias)throw std::invalid_argument("weight shape");};
 check(p.ln1,d,d);check(p.ln2,d,d);check(p.qkv,3*d*d,3*d);check(p.proj,d*d,d);check(p.fc,4*d*d,4*d);check(p.out,4*d*d,d);
 auto q=linear(norm(x,p.ln1,t),p.qkv,t,d,3*d,b);
 const size_t old=cache.used;
 std::vector<float> ctx(t*d),scores(old+t);
 for(size_t i=0;i<t;++i){std::copy_n(q.data()+i*3*d+d,d,cache.k.data()+(old+i)*d);std::copy_n(q.data()+i*3*d+2*d,d,cache.v.data()+(old+i)*d);}
 for(size_t head=0;head<h;++head)for(size_t i=0;i<t;++i){
 float mx=-INFINITY;for(size_t j=0;j<=old+i;++j){float v=0;for(size_t k=0;k<hd;++k)v+=q[i*3*d+head*hd+k]*cache.k[j*d+head*hd+k];scores[j]=v/8.f;mx=std::max(mx,scores[j]);}
 double sum=0;for(size_t j=0;j<=old+i;++j){scores[j]=std::exp(scores[j]-mx);sum+=scores[j];}
 for(size_t k=0;k<hd;++k){float v=0;for(size_t j=0;j<=old+i;++j)v+=float(scores[j]/sum)*cache.v[j*d+head*hd+k];ctx[i*d+head*hd+k]=v;}}
 auto y=linear(ctx,p.proj,t,d,d,b);for(size_t i=0;i<y.size();++i)y[i]+=x[i];
 auto z=linear(norm(y,p.ln2,t),p.fc,t,d,4*d,b);
 for(auto& v:z)v=0.5f*v*(1.f+std::tanh(0.7978845608f*(v+0.044715f*v*v*v)));
 auto o=linear(z,p.out,t,4*d,d,b);for(size_t i=0;i<o.size();++i)o[i]+=y[i];cache.used+=t;return o;
}
}
