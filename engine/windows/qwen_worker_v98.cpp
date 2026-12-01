#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// Winsock2 must precede the OpenBLAS adapter's windows.h include.
#include <winsock2.h>
#include <ws2tcpip.h>
#endif
#define GPUCPU_NATIVE_ONLY
#define GPUCPU_MODEL_NAMESPACE v98_model
#define main cached_fixture_main
#include "qwen_cached.cpp"
#undef main
#undef GPUCPU_MODEL_NAMESPACE
#ifdef _WIN32
#pragma comment(lib,"ws2_32.lib")
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <netinet/tcp.h>
#endif
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <thread>
#include <set>
#include <memory>
#include <iomanip>
#include "../native/v97_workload_planner.hpp"
namespace v98_model {
#ifdef _WIN32
using Sock=SOCKET;
using socklen_t=int;
constexpr Sock bad=INVALID_SOCKET;
inline void close_socket(Sock s){closesocket(s);}
#else
using Sock=int;
constexpr Sock bad=-1;
inline void close_socket(Sock s){close(s);}
#endif
struct TransportFailure:std::runtime_error{using std::runtime_error::runtime_error;};
struct SocketGuard{
    Sock fd=bad;~SocketGuard(){if(fd!=bad)close_socket(fd);}
    SocketGuard()=default;SocketGuard(const SocketGuard&)=delete;SocketGuard& operator=(const SocketGuard&)=delete;
};
void transfer(Sock fd,void* ptr,size_t n,bool send_data){auto p=static_cast<char*>(ptr);while(n){int k;
#ifdef _WIN32
k=send_data?send(fd,p,int(n),0):recv(fd,p,int(n),0);
#else
k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<0&&errno==EINTR)continue;
#endif
if(k<=0)throw TransportFailure("socket transfer");p+=k;n-=size_t(k);}}
void timeout(Sock fd){int yes=1;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,reinterpret_cast<const char*>(&yes),sizeof(yes));
#ifdef _WIN32
DWORD tv=5000;
#else
timeval tv{5,0};
#endif
if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&tv),sizeof(tv))||setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,reinterpret_cast<const char*>(&tv),sizeof(tv)))throw TransportFailure("timeout");}
void put(Sock fd,uint32_t v){v=htonl(v);transfer(fd,&v,4,true);}
uint32_t get(Sock fd){uint32_t v;transfer(fd,&v,4,false);return ntohl(v);}
// Only loopback sockets, transported by the externally authenticated SSH tunnel.
void address(sockaddr_in& a,int port){a.sin_family=AF_INET;a.sin_port=htons(port);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);}
Sock dial(int port){
 sockaddr_in remote{},local{};address(remote,port);address(local,port-1);local.sin_port=0;
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);int last_error=0;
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
  if(!connect(fd,reinterpret_cast<sockaddr*>(&remote),sizeof(remote))){try{timeout(fd);}catch(...){close_socket(fd);throw;}return fd;}
#ifdef _WIN32
  last_error=WSAGetLastError();
#else
  last_error=errno;
#endif
  close_socket(fd);std::this_thread::sleep_for(std::chrono::milliseconds(500));
 }while(std::chrono::steady_clock::now()<deadline);
 throw TransportFailure("connect timeout port="+std::to_string(port)+" error="+std::to_string(last_error));
}
Sock listen_local(int port){
 Sock fd=socket(AF_INET,SOCK_STREAM,0);if(fd==bad)throw std::runtime_error("socket");
 int yes=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,reinterpret_cast<const char*>(&yes),sizeof(yes));
 sockaddr_in a{};address(a,port);int rc=bind(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a));
#ifdef _WIN32
 if(rc){auto err=WSAGetLastError();close_socket(fd);throw std::runtime_error("listen bind port="+std::to_string(port)+" WSA="+std::to_string(err));}
 if(listen(fd,1)){auto err=WSAGetLastError();close_socket(fd);throw std::runtime_error("listen start WSA="+std::to_string(err));}
#else
 if(rc){auto err=errno;close_socket(fd);throw std::runtime_error("listen bind port="+std::to_string(port)+" errno="+std::to_string(err));}
 if(listen(fd,1)){auto err=errno;close_socket(fd);throw std::runtime_error("listen start errno="+std::to_string(err));}
#endif
 return fd;
}


constexpr size_t VOCAB=151936, CUT=121552;
constexpr int HEAD_PORT=28981;
struct HeadReply{uint32_t id;float best;double error;};
HeadReply local_head(const V& y,const V& ref,size_t offset){
    if(y.empty()||offset+y.size()>ref.size())throw std::runtime_error("head size");
    HeadReply r{uint32_t(offset),-INFINITY,0};
    for(size_t i=0;i<y.size();++i){
        const float v=y[i];double e=std::abs(double(v)-ref[offset+i]);
        if(!std::isfinite(v)||!std::isfinite(e)||e>0.001)throw std::runtime_error("head reference mismatch");
        r.error=std::max(r.error,e);
        if(v>r.best){r.best=v;r.id=uint32_t(offset+i);}
    }
    return r;
}


constexpr int PORT_BASE=28984;
constexpr uint32_t MAGIC=0x563938u;
struct Shard{size_t begin,end;int port;};
size_t number(const char* p){std::string s=p;if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("number");size_t used=0;auto n=std::stoull(s,&used);if(used!=s.size()||n>1000000)throw std::invalid_argument("number range");return size_t(n);}
V read_file(const std::string& path,size_t n){
    V v(n);std::ifstream f(path,std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*4))||f.peek()!=EOF)throw std::runtime_error("shard file "+path);return v;
}
void select_backend(const std::string& mode){
    if(mode=="native"){if(runtime_isa()==RuntimeIsa::legacy)throw std::runtime_error("SIMD required");configure_blas_threads(1);}
    else if(mode=="blas"){
#ifdef GPUCPU_COMPARE_OPENBLAS
        comparison_blas().configure(int(configured_fp32_threads()));
#else
        throw std::runtime_error("BLAS unavailable");
#endif
    }else throw std::invalid_argument("backend");
}
void project(const std::string& mode,const V& w,const V& x,V& y){
    MatmulShape sh{1,y.size(),D};
    if(mode=="native")native_fp32_pool().run(sh,x.data(),w.data(),y.data(),true);
    else backend_matmul(sh,x.data(),w.data(),y.data(),Backend::openblas);
}
int serve(Shard s,const std::string& mode,const std::string& fault=""){
    select_backend(mode);
    size_t n=s.end-s.begin;auto w=read_file("weights.bin",n*D);
    if(mode=="native")pack16_inplace(w,n,D);
    std::vector<V> refs;for(int i=0;i<5;++i)refs.emplace_back(read_file("ref"+std::to_string(i)+".bin",n));
    SocketGuard listener;listener.fd=listen_local(s.port);
    std::cout<<"V98_READY begin="<<s.begin<<" end="<<s.end<<std::endl;
    sockaddr_in peer{};socklen_t len=sizeof(peer);SocketGuard conn;conn.fd=accept(listener.fd,reinterpret_cast<sockaddr*>(&peer),&len);
    if(conn.fd==bad||peer.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))throw std::runtime_error("peer");
    close_socket(listener.fd);listener.fd=bad;timeout(conn.fd);auto fd=conn.fd;
    if(get(fd)!=MAGIC||get(fd)!=s.begin||get(fd)!=s.end)throw std::runtime_error("shard handshake");put(fd,MAGIC);
    for(uint32_t step=0;step<5;++step){
        if(get(fd)!=step)throw std::runtime_error("step");V x(D),y(n);transfer(fd,x.data(),D*4,false);
#ifdef GPUCPU_V98_TEST_FAULTS
        if(step==1&&fault=="drop"){std::cout<<"V98_TEST_DROP step=1"<<std::endl;return 0;}
        if(step==1&&fault=="reject"){put(fd,1);std::cout<<"V98_TEST_REJECT step=1"<<std::endl;return 0;}
#endif
        HeadReply r{};
        try{project(mode,w,x,y);r=local_head(y,refs[step],0);r.id+=uint32_t(s.begin);}
        catch(...){put(fd,1);throw;}
        char reply[24];uint32_t ok=0,seq=htonl(step),id=htonl(r.id);
        std::memcpy(reply,&ok,4);std::memcpy(reply+4,&seq,4);std::memcpy(reply+8,&id,4);std::memcpy(reply+12,&r.best,4);std::memcpy(reply+16,&r.error,8);
        transfer(fd,reply,sizeof(reply),true);
    }
    std::cout<<"V98_SERVER_PASS begin="<<s.begin<<" end="<<s.end<<std::endl;return 0;
}
int client(const std::vector<Shard>& shards){
    const char* be=std::getenv("GPUCPU_V98_BACKEND");std::string backend=be?be:"native";
    if(backend=="blas"&&!shards.empty())throw std::invalid_argument("remote head requires packed local");
    select_backend(backend);use_packed16=backend=="native";
    size_t local=shards.empty()?VOCAB:shards.front().begin,cursor=local;std::set<int> ports;
    if(!local||local%16)throw std::runtime_error("local partition");
    for(auto s:shards){if(s.begin!=cursor||s.end<=s.begin||s.end>VOCAB||s.end%16||s.port<PORT_BASE||s.port>PORT_BASE+3||!ports.insert(s.port).second)throw std::runtime_error("partition");cursor=s.end;}
    if(cursor!=VOCAB)throw std::runtime_error("partition coverage");
    size_t vocab;double theta,eps;std::ifstream c("results/qwen/config.txt");if(!(c>>vocab>>theta>>eps)||vocab!=VOCAB)return 2;
    std::vector<Layer> layers;for(size_t i=0;i<L;++i)layers.emplace_back(i);std::vector<Cache> caches(L);
    auto emb=read_matrix("model.embed_tokens.weight",vocab,D),norm=read("model.norm.weight",D);
    std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;
    while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}
    if(ids.size()<=5||ids.size()>64)return 2;std::vector<V> refs;for(size_t i=0;i<5;++i)refs.emplace_back(read("ref"+std::to_string(i),vocab));
    std::vector<std::unique_ptr<SocketGuard>> sockets;
    bool active=!shards.empty();int fallback_step=-1;std::string fallback_reason="none";
    try{for(auto s:shards){
        auto conn=std::make_unique<SocketGuard>();conn->fd=dial(s.port);put(conn->fd,MAGIC);put(conn->fd,uint32_t(s.begin));put(conn->fd,uint32_t(s.end));
        if(get(conn->fd)!=MAGIC)throw std::runtime_error("handshake rejected");
        sockets.push_back(std::move(conn));
    }}catch(const TransportFailure& e){
        sockets.clear();active=false;fallback_step=0;fallback_reason="connect";std::cout<<"V98_FALLBACK step=0 reason=connect"<<std::endl;
    }
    size_t prompt=ids.size()-5,remote_steps=0;double total=0,maxerr=0;
    for(uint32_t step=0;step<5;++step){
        size_t t=step?1:prompt,offset=step?prompt+step-1:0;auto start=std::chrono::steady_clock::now();
        V x(t*D);for(size_t i=0;i<t;++i)copy_embedding(emb,size_t(ids[offset+i]),x.data()+i*D);
        for(size_t i=0;i<L;++i)x=block(std::move(x),layers[i],t,theta,eps,backend=="native"?Backend::strict:Backend::openblas,caches[i]);
        V last(x.end()-D,x.end());last=rms(last,norm,eps);HeadReply r{};
        if(active){
            try{
                char request[4+D*4];uint32_t seq=htonl(step);std::memcpy(request,&seq,4);std::memcpy(request+4,last.data(),D*4);
                for(auto& fd:sockets)transfer(fd->fd,request,sizeof(request),true);
                V y(local);project(backend,emb,last,y);r=local_head(y,refs[step],0);
                for(size_t i=0;i<sockets.size();++i){
                    auto fd=sockets[i]->fd;if(get(fd)!=0)throw std::runtime_error("remote reference rejected");
                    char reply[20];transfer(fd,reply,sizeof(reply),false);uint32_t rs,ri;float best;double err;
                    std::memcpy(&rs,reply,4);std::memcpy(&ri,reply+4,4);std::memcpy(&best,reply+8,4);std::memcpy(&err,reply+12,8);ri=ntohl(ri);
                    if(ntohl(rs)!=step||ri<shards[i].begin||ri>=shards[i].end||!std::isfinite(best)||!std::isfinite(err)||err<0||err>0.001)throw std::runtime_error("invalid remote reply");
                    if(best>r.best||(best==r.best&&ri<r.id)){r.best=best;r.id=ri;}r.error=std::max(r.error,err);
                }
                ++remote_steps;
            }catch(const TransportFailure& e){
                sockets.clear();active=false;fallback_step=int(step);fallback_reason="transport";
                std::cout<<"V98_FALLBACK step="<<step<<" reason=transport"<<std::endl;
            }
        }
        if(!active){V y(VOCAB);project(backend,emb,last,y);r=local_head(y,refs[step],0);}
        if(r.id!=uint32_t(ids[prompt+step]))throw std::runtime_error("token mismatch");
        maxerr=std::max(maxerr,r.error);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(step)total+=sec;
        std::cout<<"step="<<step<<" seconds="<<sec<<" token="<<r.id<<std::endl;
    }
    std::cout<<"V98_RESULT matched_tokens=5 max_abs="<<maxerr<<" tok_s="<<4/total<<" remote_steps="<<remote_steps<<" fallback_step="<<fallback_step<<" fallback_reason="<<fallback_reason<<" backend="<<backend<<" threads="<<configured_fp32_threads()<<std::endl;return 0;
}
std::vector<Shard> parse_shards(int argc,char**argv,int first){
    if((argc-first)%3||argc-first>12)throw std::invalid_argument("shard arguments");
    std::vector<Shard> v;for(int i=first;i<argc;i+=3)v.push_back({number(argv[i]),number(argv[i+1]),int(number(argv[i+2]))});return v;
}
int run(int argc,char**argv){
    if(argc<2)return 2;
    std::string mode=argv[1];
    if(mode=="client")return client(parse_shards(argc,argv,2));
    if(mode=="serve"
#ifdef GPUCPU_V98_TEST_FAULTS
       ||mode=="serve-drop"||mode=="serve-reject"
#endif
       ){
        if(argc!=6)return 2;Shard s{number(argv[2]),number(argv[3]),int(number(argv[4]))};
        if(s.begin>=s.end||s.end>VOCAB||s.begin%16||s.end%16||s.port<PORT_BASE||s.port>PORT_BASE+3)return 2;
        return serve(s,argv[5],mode=="serve-drop"?"drop":mode=="serve-reject"?"reject":"");
    }
    if(mode=="auto"&&argc>=3){
        std::ifstream f(argv[2]);if(!f)return 2;
        std::vector<WorkloadPlan> plans;WorkloadPlan p;int ok;
        while(f>>p.name>>p.nodes>>p.requests>>p.seconds>>ok){
            if(ok!=0&&ok!=1)return 2;p.feasible=ok;
            if(p.requests==1&&(p.name=="single"||p.name=="head"))plans.push_back(p);
        }
        if(!f.eof())return 2;
        auto chosen=select_workload(plans,1);auto shards=parse_shards(argc,argv,3);
        if(chosen.name=="single")shards.clear();
        else if(shards.empty()||chosen.nodes!=shards.size()+1)throw std::runtime_error("selected partition mismatch");
        std::cout<<"V98_SELECTED "<<chosen.name<<" nodes="<<chosen.nodes<<std::endl;return client(shards);
    }
    return 2;
}
}
int v98_worker_main(int argc,char**argv){
#ifdef _WIN32
    WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
    int rc=1;
    try{
        if(!std::getenv("GPUCPU_FP32_ISA")){
#ifdef _WIN32
            if(_putenv_s("GPUCPU_FP32_ISA","auto"))throw std::runtime_error("ISA setup");
#else
            if(setenv("GPUCPU_FP32_ISA","auto",1))throw std::runtime_error("ISA setup");
#endif
        }
        rc=v98_model::run(argc,argv);
    }catch(const std::exception&e){std::cerr<<"V98_ERROR "<<e.what()<<std::endl;}
#ifdef _WIN32
    WSACleanup();
#endif
    return rc;
}
#ifdef GPUCPU_V98_TEST_FAULTS
int main(int argc,char**argv){return v98_worker_main(argc,argv);}
#endif
