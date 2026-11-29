#include "../engine/native/fp32_backend.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>
using namespace cpu_native;
using V=std::vector<float>;
constexpr size_t D=3584,H=28,K=4,A=128,F=18944,L=28;
V read(const std::string& n,size_t count){V x(count);std::ifstream f("results/qwen7/"+n+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(x.data()),count*4)||f.peek()!=EOF)throw std::runtime_error(n);return x;}
V mm(const V& x,const V& w,size_t t,size_t k,size_t n,Backend b){V y(t*n);backend_matmul({t,n,k},x.data(),w.data(),y.data(),b);return y;}
V rms(const V& x,const V& w,double eps){V y(x.size());for(size_t i=0;i<x.size();i+=D){double ss=0;for(size_t j=0;j<D;++j)ss+=double(x[i+j])*x[i+j];float a=1/std::sqrt(ss/D+eps);for(size_t j=0;j<D;++j)y[i+j]=x[i+j]*a*w[j];}return y;}
struct Layer{V in,post,q,k,v,o,qb,kb,vb,g,u,down;Layer(size_t i){auto p="model.layers."+std::to_string(i)+".";in=read(p+"input_layernorm.weight",D);post=read(p+"post_attention_layernorm.weight",D);q=read(p+"self_attn.q_proj.weight",D*D);k=read(p+"self_attn.k_proj.weight",K*A*D);v=read(p+"self_attn.v_proj.weight",K*A*D);o=read(p+"self_attn.o_proj.weight",D*D);qb=read(p+"self_attn.q_proj.bias",D);kb=read(p+"self_attn.k_proj.bias",K*A);vb=read(p+"self_attn.v_proj.bias",K*A);g=read(p+"mlp.gate_proj.weight",F*D);u=read(p+"mlp.up_proj.weight",F*D);down=read(p+"mlp.down_proj.weight",D*F);}};
void bias(V& x,const V& b){for(size_t i=0;i<x.size();++i)x[i]+=b[i%b.size()];}
void rope(V& x,size_t t,size_t heads,double theta,size_t offset){for(size_t i=0;i<t;++i)for(size_t h=0;h<heads;++h)for(size_t j=0;j<A/2;++j){double a=(i+offset)/std::pow(theta,double(2*j)/A);float c=std::cos(a),s=std::sin(a);size_t z=(i*heads+h)*A+j;float u=x[z],v=x[z+A/2];x[z]=u*c-v*s;x[z+A/2]=v*c+u*s;}}
struct Cache{V k,v;};
V block(V x,const Layer& l,size_t t,double theta,double eps,Backend b,Cache& cache){auto n=rms(x,l.in,eps);auto q=mm(n,l.q,t,D,D,b),k=mm(n,l.k,t,D,K*A,b),v=mm(n,l.v,t,D,K*A,b);bias(q,l.qb);bias(k,l.kb);bias(v,l.vb);size_t old=cache.k.size()/(K*A);rope(q,t,H,theta,old);rope(k,t,K,theta,old);cache.k.insert(cache.k.end(),k.begin(),k.end());cache.v.insert(cache.v.end(),v.begin(),v.end());V ctx(t*D),score(old+t);for(size_t i=0;i<t;++i)for(size_t h=0;h<H;++h){size_t kh=h/(H/K);float mx=-INFINITY;for(size_t j=0;j<=old+i;++j){float a=0;for(size_t z=0;z<A;++z)a+=q[(i*H+h)*A+z]*cache.k[(j*K+kh)*A+z];score[j]=a/std::sqrt(float(A));mx=std::max(mx,score[j]);}double sum=0;for(size_t j=0;j<=old+i;++j){score[j]=std::exp(score[j]-mx);sum+=score[j];}for(size_t z=0;z<A;++z){float a=0;for(size_t j=0;j<=old+i;++j)a+=float(score[j]/sum)*cache.v[(j*K+kh)*A+z];ctx[(i*H+h)*A+z]=a;}}auto y=mm(ctx,l.o,t,D,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];n=rms(x,l.post,eps);auto g=mm(n,l.g,t,D,F,b),u=mm(n,l.u,t,D,F,b);for(size_t i=0;i<g.size();++i)g[i]=g[i]/(1+std::exp(-g[i]))*u[i];y=mm(g,l.down,t,F,D,b);for(size_t i=0;i<x.size();++i)x[i]+=y[i];return x;}

#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cerrno>
#include <netinet/tcp.h>
#include <cstdlib>
#include <cstring>
void transfer(int fd,void* ptr,size_t n,bool send_data){auto p=static_cast<char*>(ptr);while(n){ssize_t k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<0&&errno==EINTR)continue;if(k<=0)throw std::runtime_error("socket transfer");p+=k;n-=size_t(k);}}
void timeout(int fd){const char* mode=std::getenv("PIPELINE_MODE");if(mode&&std::string(mode)!="baseline"){int yes=1;if(setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes)))throw std::runtime_error("nodelay");}timeval tv{300,0};if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv))||setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv)))throw std::runtime_error("timeout");}
void put(int fd,uint32_t v){v=htonl(v);transfer(fd,&v,4,true);}
uint32_t get(int fd){uint32_t v;transfer(fd,&v,4,false);return ntohl(v);}
bool fused(){const char* m=std::getenv("PIPELINE_MODE");return m&&std::string(m)=="fused";}
void frame(int fd,uint32_t step,uint32_t t,const float* data,size_t n){
 if(!fused()){put(fd,step);if(t)put(fd,t);transfer(fd,const_cast<float*>(data),n*4,true);return;}
 size_t header=t?8:4;std::vector<char> buf(header+n*4);uint32_t v=htonl(step);std::memcpy(buf.data(),&v,4);if(t){v=htonl(t);std::memcpy(buf.data()+4,&v,4);}std::memcpy(buf.data()+header,data,n*4);transfer(fd,buf.data(),buf.size(),true);
}
#include "../engine/native/multinode_planner.hpp"
// Remote addresses must be on an externally authenticated private VPN.
const char* endpoint(int port){static std::string key;key="GPUCPU_NODE_"+std::to_string(port-28800);const char* v=std::getenv(key.c_str());return v?v:"127.0.0.1";}
void address(sockaddr_in& a,int port){a.sin_family=AF_INET;a.sin_port=htons(port);if(inet_pton(AF_INET,endpoint(port),&a.sin_addr)!=1||a.sin_addr.s_addr==htonl(INADDR_ANY))throw std::runtime_error("explicit IPv4 required");if((ntohl(a.sin_addr.s_addr)>>24)!=127){const char* v=std::getenv("GPUCPU_AUTHENTICATED_VPN");if(!v||std::string(v)!="1")throw std::runtime_error("remote requires authenticated VPN");}}
int dial(int port){int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0)throw std::runtime_error("socket");sockaddr_in a{};address(a,port);sockaddr_in local{};address(local,28800+port-28800-1);local.sin_port=0;if(bind(fd,reinterpret_cast<sockaddr*>(&local),sizeof(local)))throw std::runtime_error("source bind");for(int attempt=0;;++attempt){if(!connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a)))break;if(attempt>=600)throw std::runtime_error("connect");close(fd);sleep(2);fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0||bind(fd,reinterpret_cast<sockaddr*>(&local),sizeof(local)))throw std::runtime_error("retry bind");}timeout(fd);return fd;}
int listen_local(int port){int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0)throw std::runtime_error("socket");int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));sockaddr_in a{};address(a,port);if(bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))||listen(fd,1))throw std::runtime_error("listen");return fd;}

int main(int argc,char** argv){
 configure_blas_threads(1);
 if(argc==2&&std::string(argv[1])=="plan"){
 std::vector<NodeProfile> ps;for(size_t rank=0;rank<4;++rank){NodeProfile p{};p.budget=(3ULL<<30)<<std::min(rank,size_t(2));p.fixed=(256ULL<<20);p.fixed_ms=rank==0?1:0;for(size_t i=0;i<L;++i){p.layer_bytes.push_back(4ULL*(2*D*D+2*K*A*D+3*D*F+4*D+2*K*A)+2*K*A*64*4);p.layer_ms.push_back(1);}ps.push_back(p);}auto plan=plan_nodes(ps,{0.5,0.5,0.5});for(auto e:plan.ends)std::cout<<e<<" ";std::cout<<std::endl;return 0;}
 if(argc!=6)return 2;size_t rank=std::stoul(argv[1]);if(rank>=4)return 2;std::vector<size_t> ends;for(int i=2;i<6;++i)ends.push_back(std::stoul(argv[i]));if(!ends[0]||ends[0]>=ends[1]||ends[1]>=ends[2]||ends[2]>=ends[3]||ends[3]!=L)return 2;
 size_t vocab;double theta,eps;std::ifstream c("results/qwen7/config.txt");if(!(c>>vocab>>theta>>eps)||vocab!=151936)return 2;
 std::vector<Layer> layers;for(size_t i=rank?ends[rank-1]:0;i<ends[rank];++i)layers.emplace_back(i);std::vector<Cache> caches(layers.size());
 auto run=[&](V x,size_t t){for(size_t i=0;i<layers.size();++i)x=block(std::move(x),layers[i],t,theta,eps,t==1?Backend::strict:Backend::openblas,caches[i]);return x;};
 int fd=rank<3?dial(28801+rank):-1;
 if(rank){int listener=listen_local(28800+rank);std::cout<<"ready"<<std::endl;sockaddr_in peer{};socklen_t len=sizeof(peer);int up=accept(listener,reinterpret_cast<sockaddr*>(&peer),&len);close(listener);in_addr expected{};if(up<0||inet_pton(AF_INET,endpoint(28800+rank-1),&expected)!=1||peer.sin_addr.s_addr!=expected.s_addr)return 3;timeout(up);for(uint32_t step=0;step<5;++step){if(get(up)!=step)return 3;size_t t=get(up);if(!t||t>64||(step&&t!=1))return 3;V x(t*D);transfer(up,x.data(),x.size()*4,false);x=run(std::move(x),t);if(fd>=0){frame(fd,step,t,x.data(),x.size());if(get(fd)!=step)return 3;transfer(fd,x.data()+(t-1)*D,D*4,false);}frame(up,step,0,x.data()+(t-1)*D,D);}close(up);}
 else{std::ifstream emb("results/qwen7/model.embed_tokens.weight.bin",std::ios::binary),head("results/qwen7/lm_head.weight.bin",std::ios::binary);if(!emb||!head)return 2;auto norm=read("model.norm.weight",D);std::ifstream f("results/qwen7/tokens.txt");std::vector<int> ids;int id;while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}if(ids.size()<=5||ids.size()>64)return 2;size_t prompt=ids.size()-5;double total=0,maxerr=0;size_t bytes=0;for(uint32_t step=0;step<5;++step){size_t t=step?1:prompt,offset=step?prompt+step-1:0;auto start=std::chrono::steady_clock::now();V x(t*D);for(size_t i=0;i<t;++i){emb.seekg(std::streamoff(ids[offset+i])*D*4);if(!emb.read(reinterpret_cast<char*>(x.data()+i*D),D*4))return 2;}x=run(std::move(x),t);frame(fd,step,t,x.data(),x.size());if(get(fd)!=step)return 3;V last(D);transfer(fd,last.data(),D*4,false);bytes+=3*(12+(t+1)*D*4);last=rms(last,norm,eps);V y(vocab);head.clear();head.seekg(0);for(size_t j=0;j<vocab;j+=1024){size_t n=std::min(size_t(1024),vocab-j);V w(n*D);if(!head.read(reinterpret_cast<char*>(w.data()),w.size()*4))return 2;auto z=mm(last,w,1,D,n,Backend::strict);std::copy(z.begin(),z.end(),y.begin()+j);}double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)total+=sec;auto ref=read("ref"+std::to_string(step),vocab);for(size_t i=0;i<vocab;++i){double e=std::abs(double(y[i])-ref[i]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[i])||e>0.03+0.001*std::abs(ref[i]))return 1;}if(int(std::max_element(y.begin(),y.end())-y.begin())!=ids[prompt+step])return 3;std::cout<<"step="<<step<<" seconds="<<sec<<std::endl;}std::cout<<"matched_tokens=5 max_abs="<<maxerr<<" cached_decode_tokens_per_second="<<4/total<<" wire_application_bytes="<<bytes<<std::endl;}if(fd>=0)close(fd);
}
