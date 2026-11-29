#pragma once
#include "fp32_backend.hpp"
#include <cmath>
namespace cpu_native {
struct Linear {std::vector<float> w,b;};
struct GPT2Block {Linear qkv,proj,fc,out,ln1,ln2;};
inline std::vector<float> norm(const std::vector<float>& x,const Linear& l,size_t t){
 constexpr size_t d=768;std::vector<float> y(x.size());
 for(size_t i=0;i<t;++i){double mean=0,var=0;for(size_t j=0;j<d;++j)mean+=x[i*d+j];mean/=d;
 for(size_t j=0;j<d;++j){double v=x[i*d+j]-mean;var+=v*v;}double inv=1/std::sqrt(var/d+1e-5);
 for(size_t j=0;j<d;++j)y[i*d+j]=float((x[i*d+j]-mean)*inv)*l.w[j]+l.b[j];}return y;
}
inline std::vector<float> linear(const std::vector<float>& x,const Linear& l,size_t t,size_t k,size_t n,Backend b){
 std::vector<float> y(t*n);backend_matmul({t,n,k},x.data(),l.w.data(),y.data(),b);
 for(size_t i=0;i<t;++i)for(size_t j=0;j<n;++j)y[i*n+j]+=l.b[j];return y;
}
// Fixed GPT2-small geometry, causal prefill only; no KV cache or dropout.
inline std::vector<float> gpt2_block(const std::vector<float>& x,const GPT2Block& p,size_t t,Backend b){
 constexpr size_t d=768,h=12,hd=64;
 if(!t||t>1024||x.size()!=t*d)throw std::invalid_argument("sequence");
 auto check=[](const Linear& l,size_t w,size_t bias){if(l.w.size()!=w||l.b.size()!=bias)throw std::invalid_argument("weight shape");};
 check(p.ln1,d,d);check(p.ln2,d,d);check(p.qkv,3*d*d,3*d);check(p.proj,d*d,d);check(p.fc,4*d*d,4*d);check(p.out,4*d*d,d);
 auto q=linear(norm(x,p.ln1,t),p.qkv,t,d,3*d,b);
 std::vector<float> ctx(t*d),scores(t);
 for(size_t head=0;head<h;++head)for(size_t i=0;i<t;++i){
 float mx=-INFINITY;for(size_t j=0;j<=i;++j){float v=0;for(size_t k=0;k<hd;++k)v+=q[i*3*d+head*hd+k]*q[j*3*d+d+head*hd+k];scores[j]=v/8.f;mx=std::max(mx,scores[j]);}
 double sum=0;for(size_t j=0;j<=i;++j){scores[j]=std::exp(scores[j]-mx);sum+=scores[j];}
 for(size_t k=0;k<hd;++k){float v=0;for(size_t j=0;j<=i;++j)v+=float(scores[j]/sum)*q[j*3*d+2*d+head*hd+k];ctx[i*d+head*hd+k]=v;}}
 auto y=linear(ctx,p.proj,t,d,d,b);for(size_t i=0;i<y.size();++i)y[i]+=x[i];
 auto z=linear(norm(y,p.ln2,t),p.fc,t,d,4*d,b);
 for(auto& v:z)v=0.5f*v*(1.f+std::tanh(0.7978845608f*(v+0.044715f*v*v*v)));
 auto o=linear(z,p.out,t,4*d,d,b);for(size_t i=0;i<o.size();++i)o[i]+=y[i];return o;
}
}
