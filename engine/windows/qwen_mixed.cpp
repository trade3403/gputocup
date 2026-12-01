#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define GPUCPU_NATIVE_ONLY
#define main local_cached_main
#include "qwen_cached.cpp"
#undef main
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib,"ws2_32.lib")
using Sock=SOCKET;
using socklen_t=int;
constexpr Sock bad=INVALID_SOCKET;
inline void close_socket(Sock s){closesocket(s);}
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <netinet/tcp.h>
using Sock=int;
constexpr Sock bad=-1;
inline void close_socket(Sock s){close(s);}
#endif
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <thread>
#include "../native/multinode_planner.hpp"
void transfer(Sock fd,void* ptr,size_t n,bool send_data){auto p=static_cast<char*>(ptr);while(n){int k=send_data?send(fd,p,int(n),0):recv(fd,p,int(n),0);if(k<=0)throw std::runtime_error("socket transfer");p+=k;n-=size_t(k);}}
void timeout(Sock fd){int yes=1;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,reinterpret_cast<const char*>(&yes),sizeof(yes));
#ifdef _WIN32
DWORD tv=60000;
#else
timeval tv{60,0};
#endif
if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&tv),sizeof(tv))||setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,reinterpret_cast<const char*>(&tv),sizeof(tv)))throw std::runtime_error("timeout");}
void put(Sock fd,uint32_t v){v=htonl(v);transfer(fd,&v,4,true);}
uint32_t get(Sock fd){uint32_t v;transfer(fd,&v,4,false);return ntohl(v);}
bool fused(){const char* m=std::getenv("PIPELINE_MODE");return m&&std::string(m)=="fused";}
void frame(Sock fd,uint32_t step,uint32_t t,const float* data,size_t n){
 if(!fused()){put(fd,step);if(t)put(fd,t);transfer(fd,const_cast<float*>(data),n*4,true);return;}
 size_t header=t?8:4;std::vector<char> buf(header+n*4);uint32_t v=htonl(step);std::memcpy(buf.data(),&v,4);if(t){v=htonl(t);std::memcpy(buf.data()+4,&v,4);}std::memcpy(buf.data()+header,data,n*4);transfer(fd,buf.data(),buf.size(),true);
}

// Remote addresses must be on an externally authenticated private VPN.
const char* endpoint(int port){static std::string key;key="GPUCPU_NODE_"+std::to_string(port-28800);const char* v=std::getenv(key.c_str());return v?v:"127.0.0.1";}
void address(sockaddr_in& a,int port){a.sin_family=AF_INET;a.sin_port=htons(port);if(inet_pton(AF_INET,endpoint(port),&a.sin_addr)!=1||a.sin_addr.s_addr==htonl(INADDR_ANY))throw std::runtime_error("explicit IPv4 required");if((ntohl(a.sin_addr.s_addr)>>24)!=127){const char* v=std::getenv("GPUCPU_AUTHENTICATED_VPN");if(!v||std::string(v)!="1")throw std::runtime_error("remote requires authenticated VPN");}}
Sock dial(int port){
 sockaddr_in remote{},local{};address(remote,port);address(local,port-1);local.sin_port=0;
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(180);int last_error=0;
 do {
  Sock fd=socket(AF_INET,SOCK_STREAM,0);if(fd==bad)throw std::runtime_error("socket");
  if(bind(fd,reinterpret_cast<sockaddr*>(&local),sizeof(local))){
#ifdef _WIN32
   last_error=WSAGetLastError();
#else
   last_error=errno;
#endif
   close_socket(fd);throw std::runtime_error("source bind error="+std::to_string(last_error));
  }
  if(!connect(fd,reinterpret_cast<sockaddr*>(&remote),sizeof(remote))){timeout(fd);return fd;}
#ifdef _WIN32
  last_error=WSAGetLastError();
#else
  last_error=errno;
#endif
  close_socket(fd);std::this_thread::sleep_for(std::chrono::milliseconds(500));
 }while(std::chrono::steady_clock::now()<deadline);
 throw std::runtime_error("connect timeout port="+std::to_string(port)+" error="+std::to_string(last_error));
}
Sock listen_local(int port){
 Sock fd=socket(AF_INET,SOCK_STREAM,0);if(fd==bad)throw std::runtime_error("socket");
 int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,reinterpret_cast<const char*>(&yes),sizeof(yes));
 sockaddr_in a{};address(a,port);int rc=bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a));
#ifdef _WIN32
 if(rc){int err=WSAGetLastError();const char* auth=std::getenv("GPUCPU_AUTHENTICATED_VPN");
  if(err==WSAEADDRNOTAVAIL&&auth&&std::string(auth)=="1"){
   std::cerr<<"VPN interface address unavailable; binding wildcard, checking peer IPv4"<<std::endl;
   a.sin_addr.s_addr=htonl(INADDR_ANY);rc=bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a));
  }
 }
 if(rc){auto err=WSAGetLastError();close_socket(fd);throw std::runtime_error("listen bind port="+std::to_string(port)+" WSA="+std::to_string(err));}
 if(listen(fd,1)){auto err=WSAGetLastError();close_socket(fd);throw std::runtime_error("listen start WSA="+std::to_string(err));}
#else
 if(rc){auto err=errno;close_socket(fd);throw std::runtime_error("listen bind port="+std::to_string(port)+" errno="+std::to_string(err));}
 if(listen(fd,1)){auto err=errno;close_socket(fd);throw std::runtime_error("listen start errno="+std::to_string(err));}
#endif
 return fd;
}

#ifdef GPUCPU_EMBED_MIXED
int mixed_model_main(int argc,char** argv){
#else
int main(int argc,char** argv){
#endif

#ifdef _WIN32
 WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
 configure_blas_threads(1);
 if(argc>=3&&(std::string(argv[1])=="plan"||std::string(argv[1])=="plan-bytes")){
 try {
 bool live=std::string(argv[1])=="plan-bytes";
 std::vector<NodeProfile> nodes;
 for(int i=2;i<argc;++i){
 std::string arg=argv[i];size_t used=0;
 if(arg.empty()||arg.find_first_not_of("0123456789")!=std::string::npos)return 2;
 auto value=std::stoull(arg,&used);if(used!=arg.size()||!value)return 2;
 if(!live&&value!=4&&value!=8&&value!=16&&value!=32)return 2;
 uint64_t available=live?value:value*(1ULL<<30);
 NodeProfile p{};p.budget=available/4*3;p.fixed=(i==2?151936ULL*D*4:0)+(256ULL<<20);p.fixed_ms=0;
 for(size_t j=0;j<L;++j){p.layer_bytes.push_back(4ULL*(2*D*D+2*K*A*D+3*D*F+4*D+2*K*A)+2*K*A*64*4);p.layer_ms.push_back(1.0);}nodes.push_back(p);}
 auto plan=plan_nodes(nodes,std::vector<double>(nodes.size()-1,0.5));for(auto e:plan.ends)std::cout<<e<<" ";std::cout<<std::endl;return 0;
 }catch(const std::exception& e){std::cerr<<"planning rejected: "<<e.what()<<std::endl;return 2;}
 }
 if(argc<3)return 2;size_t rank=std::stoul(argv[1]);std::vector<size_t> ends;for(int i=2;i<argc;++i)ends.push_back(std::stoul(argv[i]));if(ends.size()==1)ends.push_back(L);if(rank>=ends.size()||ends.back()!=L||!ends.front())return 2;for(size_t i=1;i<ends.size();++i)if(ends[i]<=ends[i-1])return 2;
 size_t vocab;double theta,eps;std::ifstream c("results/qwen/config.txt");if(!(c>>vocab>>theta>>eps)||vocab!=151936)return 2;
 std::vector<Layer> layers;for(size_t i=rank?ends[rank-1]:0;i<ends[rank];++i)layers.emplace_back(i);std::vector<Cache> caches(layers.size());
 auto run=[&](V x,size_t t){for(size_t i=0;i<layers.size();++i)x=block(std::move(x),layers[i],t,theta,eps,Backend::strict,caches[i]);return x;};
 Sock fd=rank+1<ends.size()?dial(28801+int(rank)):bad;
 if(rank){Sock listener=listen_local(28800+rank);std::cout<<"ready"<<std::endl;sockaddr_in peer{};socklen_t len=sizeof(peer);Sock up=accept(listener,reinterpret_cast<sockaddr*>(&peer),&len);close_socket(listener);in_addr expected{};if(up==bad||inet_pton(AF_INET,endpoint(28800+rank-1),&expected)!=1||peer.sin_addr.s_addr!=expected.s_addr)return 3;timeout(up);for(uint32_t step=0;step<5;++step){if(get(up)!=step)return 3;size_t t=get(up);if(!t||t>64||(step&&t!=1))return 3;V x(t*D);transfer(up,x.data(),x.size()*4,false);x=run(std::move(x),t);if(fd!=bad){frame(fd,step,t,x.data(),x.size());if(get(fd)!=step)return 3;transfer(fd,x.data()+(t-1)*D,D*4,false);}frame(up,step,0,x.data()+(t-1)*D,D);}close_socket(up);}
 else{auto emb=read("model.embed_tokens.weight",vocab*D),norm=read("model.norm.weight",D);std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}if(ids.size()<=5||ids.size()>64)return 2;size_t prompt=ids.size()-5;double total=0,maxerr=0;size_t bytes=0;for(uint32_t step=0;step<5;++step){size_t t=step?1:prompt,offset=step?prompt+step-1:0;auto start=std::chrono::steady_clock::now();V x(t*D);for(size_t i=0;i<t;++i)std::copy_n(emb.data()+size_t(ids[offset+i])*D,D,x.data()+i*D);x=run(std::move(x),t);frame(fd,step,t,x.data(),x.size());if(get(fd)!=step)return 3;V last(D);transfer(fd,last.data(),D*4,false);bytes+=(ends.size()-1)*(12+(t+1)*D*4);last=rms(last,norm,eps);auto y=mm(last,emb,1,D,vocab,Backend::strict);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)total+=sec;auto ref=read("ref"+std::to_string(step),vocab);for(size_t i=0;i<vocab;++i){double e=std::abs(double(y[i])-ref[i]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[i])||e>0.03+0.001*std::abs(ref[i]))return 1;}if(int(std::max_element(y.begin(),y.end())-y.begin())!=ids[prompt+step])return 3;std::cout<<"step="<<step<<" seconds="<<sec<<std::endl;}std::cout<<"matched_tokens=5 max_abs="<<maxerr<<" cached_decode_tokens_per_second="<<4/total<<" wire_application_bytes="<<bytes<<std::endl;}if(fd!=bad)close_socket(fd);
#ifdef _WIN32
 WSACleanup();
#endif
 return 0;
}
