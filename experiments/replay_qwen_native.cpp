#include <string>
#ifdef GPUCPU_NATIVE_ONLY
#include "../engine/native/fp32_fused_decode.hpp"
namespace cpu_native {
enum class Backend { strict, openblas };
inline void configure_blas_threads(int) {}
inline void backend_matmul(MatmulShape s,const float* a,const float* w,float* c,Backend){strict_decode_fused(s,a,w,c);}
}
#else
#include "../engine/native/fp32_backend.hpp"
#endif
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>
using namespace cpu_native;
using V=std::vector<float>;
constexpr size_t D=896,H=14,K=2,A=64,F=4864,L=24;
V read(const std::string& n,size_t count){V x(count);std::ifstream f("results/qwen/"+n+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(x.data()),count*4)||f.peek()!=EOF)throw std::runtime_error(n);return x;}
V mm(const V& x,const V& w,size_t t,size_t k,size_t n,Backend b){V y(t*n);backend_matmul({t,n,k},x.data(),w.data(),y.data(),b);return y;}
V rms(const V& x,const V& w,double eps){V y(x.size());for(size_t i=0;i<x.size();i+=D){double ss=0;for(size_t j=0;j<D;++j)ss+=double(x[i+j])*x[i+j];float a=1/std::sqrt(ss/D+eps);for(size_t j=0;j<D;++j)y[i+j]=x[i+j]*a*w[j];}return y;}
struct Layer{V in,post,q,k,v,o,qb,kb,vb,g,u,down;Layer(size_t i){auto p="model.layers."+std::to_string(i)+".";in=read(p+"input_layernorm.weight",D);post=read(p+"post_attention_layernorm.weight",D);q=read(p+"self_attn.q_proj.weight",D*D);k=read(p+"self_attn.k_proj.weight",K*A*D);v=read(p+"self_attn.v_proj.weight",K*A*D);o=read(p+"self_attn.o_proj.weight",D*D);qb=read(p+"self_attn.q_proj.bias",D);kb=read(p+"self_attn.k_proj.bias",K*A);vb=read(p+"self_attn.v_proj.bias",K*A);g=read(p+"mlp.gate_proj.weight",F*D);u=read(p+"mlp.up_proj.weight",F*D);down=read(p+"mlp.down_proj.weight",D*F);}};
void bias(V& x,const V& b){for(size_t i=0;i<x.size();++i)x[i]+=b[i%b.size()];}
void rope(V& x,size_t t,size_t heads,double theta){for(size_t i=0;i<t;++i)for(size_t h=0;h<heads;++h)for(size_t j=0;j<A/2;++j){double a=i/std::pow(theta,double(2*j)/A);float c=std::cos(a),s=std::sin(a);size_t z=(i*heads+h)*A+j;float u=x[z],v=x[z+A/2];x[z]=u*c-v*s;x[z+A/2]=v*c+u*s;}}
V block(V x,const Layer& l,size_t t,double theta,double eps,Backend b){auto n=rms(x,l.in,eps);auto q=mm(n,l.q,t,D,D,b),k=mm(n,l.k,t,D,K*A,b),v=mm(n,l.v,t,D,K*A,b);bias(q,l.qb);bias(k,l.kb);bias(v,l.vb);rope(q,t,H,theta);rope(k,t,K,theta);V ctx(t*D),score(t);for(size_t i=0;i<t;++i)for(size_t h=0;h<H;++h){size_t kh=h/(H/K);float mx=-INFINITY;for(size_t j=0;j<=i;++j){float a=0;for(size_t z=0;z<A;++z)a+=q[(i*H+h)*A+z]*k[(j*K+kh)*A+z];score[j]=a/8;mx=std::max(mx,score[j]);}double sum=0;for(size_t j=0;j<=i;++j){score[j]=std::exp(score[j]-mx);sum+=score[j];}for(size_t z=0;z<A;++z){float a=0;for(size_t j=0;j<=i;++j)a+=float(score[j]/sum)*v[(j*K+kh)*A+z];ctx[(i*H+h)*A+z]=a;}}auto y=mm(ctx,l.o,t,D,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];n=rms(x,l.post,eps);auto g=mm(n,l.g,t,D,F,b),u=mm(n,l.u,t,D,F,b);for(size_t i=0;i<g.size();++i)g[i]=g[i]/(1+std::exp(-g[i]))*u[i];y=mm(g,l.down,t,F,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];return x;}
int main(int argc,char** argv){configure_blas_threads(1);Backend b=argc>1&&std::string(argv[1])=="native"?Backend::strict:Backend::openblas;size_t vocab;double theta,eps;std::ifstream c("results/qwen/config.txt");if(!(c>>vocab>>theta>>eps)||vocab!=151936)return 2;auto emb=read("model.embed_tokens.weight",vocab*D),norm=read("model.norm.weight",D);std::vector<Layer> layers;for(size_t i=0;i<L;++i)layers.emplace_back(i);std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}if(ids.size()<=5)return 2;size_t prompt=ids.size()-5;double total=0,maxerr=0;for(size_t step=0;step<5;++step){size_t t=prompt+step;auto start=std::chrono::steady_clock::now();V x(t*D);for(size_t i=0;i<t;++i)std::copy_n(emb.data()+size_t(ids[i])*D,D,x.data()+i*D);for(auto& l:layers)x=block(std::move(x),l,t,theta,eps,b);V last(x.end()-D,x.end());last=rms(last,norm,eps);auto y=mm(last,emb,1,D,vocab,b);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();total+=sec;auto ref=read("ref"+std::to_string(step),vocab);for(size_t i=0;i<vocab;++i){double e=std::abs(double(y[i])-ref[i]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[i])||e>0.03+0.001*std::abs(ref[i])){std::cerr<<"logit mismatch "<<step<<" "<<i<<" "<<e<<std::endl;return 1;}}if(int(std::max_element(y.begin(),y.end())-y.begin())!=ids[t])return 3;std::cout<<"step="<<step<<" seconds="<<sec<<std::endl;}std::cout<<"matched_tokens=5 max_abs="<<maxerr<<" full_recompute_tokens_per_second="<<5/total<<std::endl;}
