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
#define main local_cached_main
#include "qwen_cached.cpp"
#undef main
#ifdef _WIN32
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

// Only loopback sockets, transported by the externally authenticated SSH tunnel.
void address(sockaddr_in& a,int port){a.sin_family=AF_INET;a.sin_port=htons(port);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);}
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

// V9.6: one low-frequency vocabulary collective per generated token.
// Remote ranks hold only their own FP32 rows and matching reference slices.
#include <filesystem>
#include <iomanip>
#include <set>
#include <memory>
struct Shard {size_t begin,end;int port;};
constexpr int PORT_BASE=28984;
constexpr size_t HYBRID_PORT=28984;
size_t number(const char* p){
    std::string s=p;if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("numeric argument");
    return std::stoul(s);
}
V read_file(const std::string& path,size_t n){
    V v(n);std::ifstream f(path,std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*4))||f.peek()!=EOF)throw std::runtime_error("shard file "+path);
    return v;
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
int calibrate(const std::string& mode){
    select_backend(mode);
    constexpr size_t N=16384;
    auto w=read_file("calibration.bin",N*D);V x(D),y(N),ref(N);
    for(size_t i=0;i<D;++i)x[i]=float(int(i%97)-48)/4096.f;
    fp32_direct({1,N,D},x.data(),w.data(),ref.data());
    if(mode=="native")pack16_inplace(w,N,D);
    project(mode,w,x,y);
    std::vector<double> ms;
    for(int j=0;j<5;++j){
        auto t=std::chrono::steady_clock::now();project(mode,w,x,y);
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        if(!std::isfinite(sec)||sec<=0)throw std::runtime_error("timer");
        for(size_t i=0;i<N;++i){double e=std::abs(double(y[i])-ref[i]);if(!std::isfinite(e)||e>0.001)throw std::runtime_error("calibration parity");}
        ms.push_back(sec);
    }
    std::sort(ms.begin(),ms.end());
    std::cout<<std::setprecision(10)<<"V97_CALIBRATION rows="<<N<<" backend="<<mode<<" threads="<<configured_fp32_threads()<<" seconds="<<ms[2]<<" rows_per_s="<<N/ms[2]<<std::endl;return 0;
}
// Optional contiguous suffix of complete transformer layers, one round trip
// per token/prefill, then the existing vocabulary shard collective.
size_t suffix_layers(){
    const char* p=std::getenv("GPUCPU_V97_SUFFIX");
    size_t n=p?number(p):0;if(n>=L)throw std::invalid_argument("suffix layers");return n;
}
int serve(Shard s,const std::string& mode){
    size_t suffix=suffix_layers();
    if(suffix&&s.port!=HYBRID_PORT)throw std::invalid_argument("suffix rank");
    select_backend(mode);
    size_t n=s.end-s.begin;auto w=read_file("weights.bin",n*D);
    if(mode=="native")pack16_inplace(w,n,D);
    std::vector<Layer> layers;std::vector<Cache> caches(suffix);double theta=0,eps=0;
    if(suffix){
        const char* root=std::getenv("GPUCPU_V97_MODEL");
        if(!root||!*root)throw std::runtime_error("model root required");
        auto old=std::filesystem::current_path();std::filesystem::current_path(root);
        size_t vocab;std::ifstream c("results/qwen/config.txt");
        if(!(c>>vocab>>theta>>eps)||vocab!=VOCAB)throw std::runtime_error("configuration");
        use_packed16=(mode=="native");
        for(size_t i=L-suffix;i<L;++i)layers.emplace_back(i);
        std::filesystem::current_path(old);
    }
    std::vector<V> refs;for(int i=0;i<5;++i)refs.emplace_back(read_file("ref"+std::to_string(i)+".bin",n));
    Sock listener=listen_local(s.port);std::cout<<"V97_READY begin="<<s.begin<<" end="<<s.end<<std::endl;
    sockaddr_in peer{};socklen_t len=sizeof(peer);Sock fd=accept(listener,reinterpret_cast<sockaddr*>(&peer),&len);close_socket(listener);
    if(fd==bad||peer.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))throw std::runtime_error("peer");timeout(fd);
    if(get(fd)!=s.begin||get(fd)!=s.end||get(fd)!=suffix)throw std::runtime_error("shard handshake");put(fd,0x563937u);
    double total=0,layer_total=0;
    for(uint32_t step=0;step<5;++step){
        if(suffix){
            if(get(fd)!=step)throw std::runtime_error("layer step");
            size_t t=get(fd);if(!t||t>64||(step&&t!=1))throw std::runtime_error("layer rows");
            V hidden(t*D);transfer(fd,hidden.data(),hidden.size()*4,false);
            auto ls=std::chrono::steady_clock::now();
            for(size_t i=0;i<suffix;++i)hidden=block(std::move(hidden),layers[i],t,theta,eps,mode=="native"?Backend::strict:Backend::openblas,caches[i]);
            if(step)layer_total+=std::chrono::duration<double>(std::chrono::steady_clock::now()-ls).count();
            for(float v:hidden)if(!std::isfinite(v))throw std::runtime_error("hidden finite");
            put(fd,step);transfer(fd,hidden.data()+(t-1)*D,D*4,true);
        }
        if(get(fd)!=step)throw std::runtime_error("step");
        V x(D),y(n);transfer(fd,x.data(),D*4,false);
        auto t=std::chrono::steady_clock::now();project(mode,w,x,y);
        // Match the reference slice with absolute error, no need for full refs.
        auto r=local_head(y,refs[step],0);r.id+=uint32_t(s.begin);
        if(step)total+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        char reply[20];uint32_t seq=htonl(step),id=htonl(r.id);
        std::memcpy(reply,&seq,4);std::memcpy(reply+4,&id,4);std::memcpy(reply+8,&r.best,4);std::memcpy(reply+12,&r.error,8);
        transfer(fd,reply,sizeof(reply),true);
    }
    close_socket(fd);std::cout<<"V97_SERVER_PASS begin="<<s.begin<<" end="<<s.end<<" head_s="<<total/4<<" backend="<<mode<<" threads="<<configured_fp32_threads()<<" suffix="<<suffix<<" layer_s="<<layer_total/4<<std::endl;return 0;
}
int client(const std::vector<Shard>& shards){
    size_t suffix=suffix_layers();
    if(suffix&&(shards.size()!=1||shards[0].port!=HYBRID_PORT))throw std::invalid_argument("hybrid requires PC01 head shard");
    const char* be=std::getenv("GPUCPU_V97_LOCAL_BACKEND");std::string backend=be?be:"native";
    if(backend=="blas"&&!shards.empty())throw std::invalid_argument("remote head requires packed local");
    select_backend(backend);use_packed16=(backend=="native");
    size_t local=shards.empty()?VOCAB:shards.front().begin;
    if(!local||local%16)throw std::runtime_error("local partition");
    size_t cursor=local;std::set<int> ports;
    for(auto s:shards){if(s.begin!=cursor||s.end<=s.begin||s.end>VOCAB||s.end%16||!ports.insert(s.port).second)throw std::runtime_error("partition");cursor=s.end;}
    if(cursor!=VOCAB)throw std::runtime_error("partition coverage");
    std::cout<<"V97_CLIENT nodes="<<shards.size()+1<<" local_rows="<<local<<" threads="<<configured_fp32_threads()<<" suffix="<<suffix<<" backend="<<backend<<std::endl;
    size_t vocab;double theta,eps;std::ifstream c("results/qwen/config.txt");
    if(!(c>>vocab>>theta>>eps)||vocab!=VOCAB)return 2;
    std::vector<Layer> layers;for(size_t i=0;i<L-suffix;++i)layers.emplace_back(i);
    std::vector<Cache> caches(L);
    auto emb=read_matrix("model.embed_tokens.weight",vocab,D),norm=read("model.norm.weight",D);
    std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;
    while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}
    if(ids.size()<=5||ids.size()>64)return 2;
    std::vector<V> refs;for(size_t i=0;i<5;++i)refs.emplace_back(read("ref"+std::to_string(i),vocab));
    std::vector<Sock> fds;
    for(auto s:shards){auto fd=dial(s.port);put(fd,uint32_t(s.begin));put(fd,uint32_t(s.end));put(fd,uint32_t(s.port==HYBRID_PORT?suffix:0));if(get(fd)!=0x563937u)throw std::runtime_error("handshake");fds.push_back(fd);}
    size_t prompt=ids.size()-5,bytes=16*shards.size();double total=0,headtotal=0,waittotal=0,maxerr=0,layertotal=0;
    for(uint32_t step=0;step<5;++step){
        size_t t=step?1:prompt,offset=step?prompt+step-1:0;auto start=std::chrono::steady_clock::now();
        V x(t*D);for(size_t i=0;i<t;++i)copy_embedding(emb,size_t(ids[offset+i]),x.data()+i*D);
        auto ls=std::chrono::steady_clock::now();
        for(size_t i=0;i<layers.size();++i)x=block(std::move(x),layers[i],t,theta,eps,backend=="native"?Backend::strict:Backend::openblas,caches[i]);
        V last(D);
        if(suffix){
            put(fds[0],step);put(fds[0],uint32_t(t));transfer(fds[0],x.data(),x.size()*4,true);
            if(get(fds[0])!=step)throw std::runtime_error("layer response");
            transfer(fds[0],last.data(),D*4,false);
            for(float v:last)if(!std::isfinite(v))throw std::runtime_error("layer response finite");
            bytes+=12+(t+1)*D*4;
        }else std::copy(x.end()-D,x.end(),last.begin());
        if(step)layertotal+=std::chrono::duration<double>(std::chrono::steady_clock::now()-ls).count();
        last=rms(last,norm,eps);
        auto hs=std::chrono::steady_clock::now();
        char request[4+D*4];uint32_t seq=htonl(step);std::memcpy(request,&seq,4);std::memcpy(request+4,last.data(),D*4);
        for(auto fd:fds)transfer(fd,request,sizeof(request),true);
        V y(local);project(backend,emb,last,y);
        auto r=local_head(y,refs[step],0);auto ws=std::chrono::steady_clock::now();
        for(size_t i=0;i<fds.size();++i){
            char reply[20];transfer(fds[i],reply,sizeof(reply),false);uint32_t rs,ri;float best;double err;
            std::memcpy(&rs,reply,4);std::memcpy(&ri,reply+4,4);std::memcpy(&best,reply+8,4);std::memcpy(&err,reply+12,8);
            ri=ntohl(ri);if(ntohl(rs)!=step||ri<shards[i].begin||ri>=shards[i].end||!std::isfinite(best)||!std::isfinite(err)||err<0||err>0.001)throw std::runtime_error("reply");
            if(best>r.best||(best==r.best&&ri<r.id)){r.best=best;r.id=ri;}r.error=std::max(r.error,err);bytes+=sizeof(request)+sizeof(reply);
        }
        double wait=std::chrono::duration<double>(std::chrono::steady_clock::now()-ws).count();
        double hsec=std::chrono::duration<double>(std::chrono::steady_clock::now()-hs).count(),sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if(step){total+=sec;headtotal+=hsec;waittotal+=wait;}
        if(r.id!=uint32_t(ids[prompt+step]))throw std::runtime_error("token mismatch");
        maxerr=std::max(maxerr,r.error);
        std::cout<<"step="<<step<<" seconds="<<sec<<" head_seconds="<<hsec<<" wait_seconds="<<wait<<std::endl;
    }
    for(auto fd:fds)close_socket(fd);
    std::cout<<"V97_RESULT matched_tokens=5 max_abs="<<maxerr<<" tok_s="<<4/total<<" head_s="<<headtotal/4<<" wait_s="<<waittotal/4<<" bytes="<<bytes<<" layer_s="<<layertotal/4<<std::endl;return 0;
}
int main(int argc,char**argv){
#ifdef _WIN32
    WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
    try{
        if(argc<2)return 2;std::string mode=argv[1];int rc;
        if(mode=="calibrate"&&argc==3)rc=calibrate(argv[2]);
        else if(mode=="serve"&&argc==6){
            Shard s{number(argv[2]),number(argv[3]),int(number(argv[4]))};
            if(s.begin>=s.end||s.end>VOCAB||s.begin%16||s.end%16||s.port<PORT_BASE||s.port>PORT_BASE+3)return 2;
            rc=serve(s,argv[5]);
        }else if(mode=="client"&&(argc-2)%3==0&&argc<=14){
            std::vector<Shard> shards;for(int i=2;i<argc;i+=3)shards.push_back({number(argv[i]),number(argv[i+1]),int(number(argv[i+2]))});
            rc=client(shards);
        }else return 2;
#ifdef _WIN32
        WSACleanup();
#endif
        return rc;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
