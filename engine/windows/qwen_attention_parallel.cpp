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
constexpr int HEAD_PORT=28983;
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
V tail_weights(){
    V w((VOCAB-CUT)*D);
    std::ifstream f("results/qwen/model.embed_tokens.weight.bin",std::ios::binary);
    f.seekg(std::streamoff(CUT*D*sizeof(float)));
    if(!f.read(reinterpret_cast<char*>(w.data()),std::streamsize(w.size()*sizeof(float)))||f.peek()!=EOF)throw std::runtime_error("head weights");
    return w;
}

// Gate and up weights W[N,K]: split output rows. Down weights W[D,F]:
// split input columns with identical boundaries. Partial down outputs sum in FP32.
// The idea follows standard tensor-parallel MLPs; no upstream code copied.
constexpr size_t ATTN_CUT=7; // one complete GQA group on each node
V slice_weight(const std::string& name,size_t n,size_t k,size_t rb,size_t re,size_t cb,size_t ce){
    if(rb>=re||re>n||cb>=ce||ce>k)throw std::invalid_argument("shard range");
    auto full=read(name,n*k);
    if(rb==0&&re==n&&cb==0&&ce==k)return full;
    V shard(checked_elements(re-rb,ce-cb));
    for(size_t r=rb;r<re;++r)std::copy_n(full.data()+r*k+cb,ce-cb,shard.data()+(r-rb)*(ce-cb));
    return shard;
}
struct FfnShard {
    size_t width;
    V g,u,d;
    bool packed;
    FfnShard(size_t layer,size_t begin,size_t end,bool p):width(end-begin),packed(p){
        if(begin>=end||end>F||begin%16||end%16)throw std::invalid_argument("FFN shard");
        auto prefix="model.layers."+std::to_string(layer)+".mlp.";
        g=slice_weight(prefix+"gate_proj.weight",F,D,begin,end,0,D);
        u=slice_weight(prefix+"up_proj.weight",F,D,begin,end,0,D);
        d=slice_weight(prefix+"down_proj.weight",D,F,0,D,begin,end);
        if(packed){pack16_inplace(g,width,D);pack16_inplace(u,width,D);pack16_inplace(d,D,width);}
    }
    V forward(const V& x,size_t t,Backend backend)const{
        V a(t*width),b(t*width),y(t*D);
        auto run=[&](MatmulShape s,const V& in,const V& w,V& out){
            if(packed)native_fp32_pool().run(s,in.data(),w.data(),out.data(),true);
            else backend_matmul(s,in.data(),w.data(),out.data(),backend);
        };
        run({t,width,D},x,g,a);run({t,width,D},x,u,b);
        for(size_t i=0;i<a.size();++i)a[i]=a[i]/(1+std::exp(-a[i]))*b[i];
        run({t,D,width},a,d,y);return y;
    }
};

// Qwen GQA: 14 Q heads, 2 KV heads. Keep a complete 7:1 group
// on each rank. Only normalized input and partial O output cross the link.
struct AttentionShard {
    static constexpr size_t QH=H/K, WIDTH=QH*A;
    V q,k,v,o,qb,kb,vb;
    bool packed;
    Cache cache;
    AttentionShard(size_t layer,size_t group,bool p):packed(p){
        static_assert(K==2&&H%K==0&&WIDTH%16==0,"GQA partition");
        if(group>=K)throw std::invalid_argument("attention group");
        auto prefix="model.layers."+std::to_string(layer)+".self_attn.";
        size_t begin=group*WIDTH, end=begin+WIDTH, kb0=group*A;
        q=slice_weight(prefix+"q_proj.weight",D,D,begin,end,0,D);
        k=slice_weight(prefix+"k_proj.weight",K*A,D,kb0,kb0+A,0,D);
        v=slice_weight(prefix+"v_proj.weight",K*A,D,kb0,kb0+A,0,D);
        o=slice_weight(prefix+"o_proj.weight",D,D,0,D,begin,end);
        auto bias_slice=[&](const char* name,size_t total,size_t offset,size_t n){
            auto all=read(prefix+name,total);return V(all.begin()+offset,all.begin()+offset+n);
        };
        qb=bias_slice("q_proj.bias",D,begin,WIDTH);
        kb=bias_slice("k_proj.bias",K*A,kb0,A);
        vb=bias_slice("v_proj.bias",K*A,kb0,A);
        if(packed){pack16_inplace(q,WIDTH,D);pack16_inplace(k,A,D);pack16_inplace(v,A,D);pack16_inplace(o,D,WIDTH);}
    }
    V forward(const V& x,size_t t,double theta,Backend backend){
        if(!t||x.size()!=t*D||cache.k.size()!=cache.v.size()||cache.k.size()%A)throw std::invalid_argument("attention shape");
        size_t old=cache.k.size()/A;
        if(old+t>64)throw std::invalid_argument("attention context budget");
        auto mul=[&](const V& in,const V& w,size_t n,size_t kk){
            V out(t*n);MatmulShape sh{t,n,kk};
            if(packed)native_fp32_pool().run(sh,in.data(),w.data(),out.data(),true);
            else backend_matmul(sh,in.data(),w.data(),out.data(),backend);
            return out;
        };
        auto qs=mul(x,q,WIDTH,D),ks=mul(x,k,A,D),vs=mul(x,v,A,D);
        bias(qs,qb);bias(ks,kb);bias(vs,vb);
        rope(qs,t,QH,theta,old);rope(ks,t,1,theta,old);
        cache.k.insert(cache.k.end(),ks.begin(),ks.end());cache.v.insert(cache.v.end(),vs.begin(),vs.end());
        V ctx(t*WIDTH),score(old+t);
        for(size_t i=0;i<t;++i)for(size_t h=0;h<QH;++h){
            float mx=-INFINITY;
            for(size_t j=0;j<=old+i;++j){
                float a=0;for(size_t z=0;z<A;++z)a+=qs[(i*QH+h)*A+z]*cache.k[j*A+z];
                score[j]=a/8;mx=std::max(mx,score[j]);
            }
            double sum=0;for(size_t j=0;j<=old+i;++j){score[j]=std::exp(score[j]-mx);sum+=score[j];}
            for(size_t z=0;z<A;++z){
                float a=0;for(size_t j=0;j<=old+i;++j)a+=float(score[j]/sum)*cache.v[j*A+z];
                ctx[(i*QH+h)*A+z]=a;
            }
        }
        return mul(ctx,o,D,WIDTH);
    }
};
using Clock=std::chrono::steady_clock;
double seconds_since(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void send_attn(Sock fd,uint32_t seq,uint32_t t,const V& x){
    if(x.size()!=size_t(t)*D)throw std::invalid_argument("activation size");
    std::vector<char> buf(8+x.size()*sizeof(float));uint32_t q=htonl(seq),rows=htonl(t);
    std::memcpy(buf.data(),&q,4);std::memcpy(buf.data()+4,&rows,4);std::memcpy(buf.data()+8,x.data(),x.size()*sizeof(float));
    transfer(fd,buf.data(),buf.size(),true);
}
void send_partial(Sock fd,uint32_t seq,const V& y){
    std::vector<char> buf(4+y.size()*sizeof(float));uint32_t q=htonl(seq);
    std::memcpy(buf.data(),&q,4);std::memcpy(buf.data()+4,y.data(),y.size()*sizeof(float));transfer(fd,buf.data(),buf.size(),true);
}
int serve(bool attn){
#ifndef GPUCPU_COMPARE_OPENBLAS
    (void)attn;throw std::runtime_error("server requires BLAS adapter");
#else
    comparison_blas().configure(int(configured_fp32_threads()));
    size_t vocab;double theta,eps;std::ifstream config("results/qwen/config.txt");
    if(!(config>>vocab>>theta>>eps)||vocab!=VOCAB)return 2;
    std::vector<AttentionShard> shards;shards.reserve(L);
    if(attn)for(size_t i=0;i<L;++i)shards.emplace_back(i,1,false);
    auto w=tail_weights();std::vector<V> refs;
    for(size_t i=0;i<5;++i)refs.emplace_back(read("ref"+std::to_string(i),VOCAB));
    Sock listener=listen_local(HEAD_PORT);std::cout<<"V93_READY mode="<<(attn?"attn":"head")<<std::endl;
    sockaddr_in peer{};socklen_t len=sizeof(peer);Sock fd=accept(listener,reinterpret_cast<sockaddr*>(&peer),&len);close_socket(listener);
    if(fd==bad||peer.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))throw std::runtime_error("peer");timeout(fd);
    if(get(fd)!=uint32_t(attn)||get(fd)!=ATTN_CUT)throw std::runtime_error("shard handshake");
    put(fd,0x563933u);
    size_t requests=0;double compute=0;
    for(uint32_t step=0;step<5;++step){
        if(attn)for(uint32_t i=0;i<L;++i){
            const uint32_t seq=step*uint32_t(L)+i;
            if(get(fd)!=seq)throw std::runtime_error("Attention request sequence");
            uint32_t t=get(fd);if(!t||t>64||(step&&t!=1))throw std::runtime_error("Attention rows");
            V x(size_t(t)*D);transfer(fd,x.data(),x.size()*sizeof(float),false);
            auto ts=Clock::now();auto y=shards[i].forward(x,t,theta,Backend::openblas);if(step)compute+=seconds_since(ts);
            send_partial(fd,seq,y);++requests;
        }
        if(get(fd)!=step)throw std::runtime_error("head step");
        V x(D),y(VOCAB-CUT);transfer(fd,x.data(),D*sizeof(float),false);
        comparison_blas().matmul({1,VOCAB-CUT,D},x.data(),w.data(),y.data());
        auto r=local_head(y,refs[step],CUT);
        put(fd,step);put(fd,r.id);transfer(fd,&r.best,sizeof(r.best),true);transfer(fd,&r.error,sizeof(r.error),true);
    }
    close_socket(fd);
    std::cout<<"V93_SERVER_PASS requests="<<requests<<" attn_decode_compute_s="<<compute/4<<std::endl;return 0;
#endif
}
int client(bool attn){
    if(runtime_isa()==RuntimeIsa::legacy)throw std::runtime_error("packed requires SIMD");
    use_packed16=true;configure_blas_threads(1);
    std::cout<<"FP32_NATIVE_THREADS="<<native_fp32_pool().threads()<<" V93_MODE="<<(attn?"attn":"head")<<" ATTN_CUT="<<ATTN_CUT<<std::endl;
    size_t vocab;double theta,eps;std::ifstream c("results/qwen/config.txt");
    if(!(c>>vocab>>theta>>eps)||vocab!=VOCAB)return 2;
    std::vector<Layer> layers;layers.reserve(L);
    std::vector<FfnShard> shards;shards.reserve(L);
    std::vector<AttentionShard> attn_shards;attn_shards.reserve(L);
    for(size_t i=0;i<L;++i){layers.emplace_back(i,false);shards.emplace_back(i,0,F,true);if(attn)attn_shards.emplace_back(i,0,true);}
    std::vector<Cache> caches(L);
    auto emb=read_matrix("model.embed_tokens.weight",vocab,D),norm=read("model.norm.weight",D);
    std::ifstream f("results/qwen/tokens.txt");std::vector<int> ids;int id;
    while(f>>id){if(id<0||size_t(id)>=vocab)return 2;ids.push_back(id);}
    if(ids.size()<=5||ids.size()>64)return 2;
    std::vector<V> refs;for(size_t i=0;i<5;++i)refs.emplace_back(read("ref"+std::to_string(i),vocab));
    Sock fd=dial(HEAD_PORT);put(fd,uint32_t(attn));put(fd,ATTN_CUT);if(get(fd)!=0x563933u)throw std::runtime_error("handshake");
    size_t prompt=ids.size()-5;double total=0,maxerr=0,headtotal=0,attntotal=0,waittotal=0;size_t bytes=12,requests=0;
    for(uint32_t step=0;step<5;++step){
        const size_t t=step?1:prompt,offset=step?prompt+step-1:0;auto start=Clock::now();
        V x(t*D);for(size_t i=0;i<t;++i)copy_embedding(emb,size_t(ids[offset+i]),x.data()+i*D);
        double attnsec=0,waitsec=0;
        for(size_t i=0;i<L;++i){
            auto ts=Clock::now();
            const uint32_t seq=step*uint32_t(L)+uint32_t(i);
            if(attn){
                auto n=rms(x,layers[i].in,eps);
                send_attn(fd,seq,uint32_t(t),n);
                auto y=attn_shards[i].forward(n,t,theta,Backend::strict);
                auto ws=Clock::now();
                if(get(fd)!=seq)throw std::runtime_error("attention response sequence");
                V partial(t*D);transfer(fd,partial.data(),partial.size()*sizeof(float),false);
                waitsec+=seconds_since(ws);
                for(size_t j=0;j<y.size();++j){
                    if(!std::isfinite(partial[j]))throw std::runtime_error("attention finite");
                    y[j]+=partial[j];x[j]+=y[j];
                }
                bytes+=12+2*t*D*sizeof(float);++requests;
            }else x=attention_block(std::move(x),layers[i],t,theta,eps,Backend::strict,caches[i]);
            attnsec+=seconds_since(ts);
            auto n=rms(x,layers[i].post,eps);
            auto y=shards[i].forward(n,t,Backend::strict);
            for(size_t j=0;j<x.size();++j)x[j]+=y[j];
        }
        V last(x.end()-D,x.end());last=rms(last,norm,eps);
        auto hs=Clock::now();put(fd,step);transfer(fd,last.data(),D*sizeof(float),true);
        V y(CUT);native_fp32_pool().run({1,y.size(),D},last.data(),emb.data(),y.data(),true);
        if(get(fd)!=step)throw std::runtime_error("head response step");
        HeadReply remote{};remote.id=get(fd);transfer(fd,&remote.best,sizeof(remote.best),false);transfer(fd,&remote.error,sizeof(remote.error),false);
        if(remote.id<CUT||remote.id>=VOCAB||!std::isfinite(remote.best)||!std::isfinite(remote.error)||remote.error<0||remote.error>0.001)throw std::runtime_error("head response");
        bytes+=4+D*sizeof(float)+4+4+sizeof(float)+sizeof(double);
        auto r=local_head(y,refs[step],0);r.error=std::max(r.error,remote.error);
        if(remote.best>r.best){r.best=remote.best;r.id=remote.id;}
        double hsec=seconds_since(hs),sec=seconds_since(start);
        if(step){total+=sec;headtotal+=hsec;attntotal+=attnsec;waittotal+=waitsec;}
        if(r.id!=uint32_t(ids[prompt+step]))throw std::runtime_error("token mismatch");
        maxerr=std::max(maxerr,r.error);
        std::cout<<"step="<<step<<" seconds="<<sec<<" attn_seconds="<<attnsec<<" wait_seconds="<<waitsec<<std::endl;
    }
    close_socket(fd);
    std::cout<<"V93_RESULT matched_tokens=5 max_abs="<<maxerr<<" cached_decode_tokens_per_second="<<4/total<<" attn_decode_seconds="<<attntotal/4<<" wait_decode_seconds="<<waittotal/4<<" head_decode_seconds="<<headtotal/4<<" wire_application_bytes="<<bytes<<" requests="<<requests<<" prompt="<<prompt<<std::endl;return 0;
}
int main(int argc,char**argv){
#ifdef _WIN32
    WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
    try{
        if(argc!=2)return 2;std::string m=argv[1];int rc;
        if(m=="serve-head"||m=="serve-attn")rc=serve(m=="serve-attn");
        else if(m=="head"||m=="attn")rc=client(m=="attn");else return 2;
#ifdef _WIN32
        WSACleanup();
#endif
        return rc;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
