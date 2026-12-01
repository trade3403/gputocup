// Five-rank FP32 collective experiment using the verified V9.1 loopback TCP helpers.
// All sockets are persistent. SSH forwarding is configured by the test harness.
#define main v91_network_main
#include "v9_network_profile.cpp"
#undef main
#include <array>
#include <mutex>
#include <condition_variable>
#include <future>
#include <cmath>
#include <exception>
constexpr int P=5;
constexpr int BASE=29000;
int edge_port(int i,int j){return BASE+std::min(i,j)*P+std::max(i,j);}
using V=std::vector<float>;
struct Links {
    int rank;
    std::array<Sock,P> fd;
    explicit Links(int r):rank(r){
        fd.fill(bad);std::array<Sock,P> listeners;listeners.fill(bad);
        try{
            for(int j=r+1;j<P;++j)listeners[j]=listen_local(edge_port(r,j));
            std::cout<<"V94_LISTEN_READY rank="<<r<<std::endl;
            for(int j=0;j<r;++j){fd[j]=dial(edge_port(r,j));put(fd[j],uint32_t(r));if(get(fd[j])!=uint32_t(j))throw std::runtime_error("peer rank");}
            for(int j=r+1;j<P;++j){
                sockaddr_in peer{};socklen_t len=sizeof(peer);
                fd[j]=accept(listeners[j],reinterpret_cast<sockaddr*>(&peer),&len);
                close_socket(listeners[j]);listeners[j]=bad;
                if(fd[j]==bad||peer.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))throw std::runtime_error("peer address");
                timeout(fd[j]);if(get(fd[j])!=uint32_t(j))throw std::runtime_error("peer rank");put(fd[j],uint32_t(r));
            }
        }catch(...){for(auto s:listeners)if(s!=bad)close_socket(s);for(auto s:fd)if(s!=bad)close_socket(s);throw;}
    }
    ~Links(){for(auto s:fd)if(s!=bad)close_socket(s);}
    void barrier(){
        if(rank==0){for(int j=1;j<P;++j)if(get(fd[j])!=0x94u)throw std::runtime_error("barrier");for(int j=1;j<P;++j)put(fd[j],0x94u);}
        else{put(fd[0],0x94u);if(get(fd[0])!=0x94u)throw std::runtime_error("barrier");}
    }
};
// One persistent sender thread, no thread creation inside ring rounds.
class Sender {
    std::mutex m;std::condition_variable cv;
    bool stop=false,pending=false,done=true;
    Sock fd=bad;float* ptr=nullptr;size_t bytes=0;
    std::exception_ptr error;
    std::thread worker;
public:
    Sender():worker([this]{
        std::unique_lock<std::mutex> lock(m);
        for(;;){
            cv.wait(lock,[&]{return stop||pending;});
            if(stop&&!pending)return;
            auto s=fd;auto p=ptr;auto n=bytes;pending=false;lock.unlock();
            std::exception_ptr e;try{transfer(s,p,n,true);}catch(...){e=std::current_exception();}
            lock.lock();error=e;done=true;cv.notify_all();
        }
    }){}
    ~Sender(){{std::lock_guard<std::mutex> l(m);stop=true;}cv.notify_all();worker.join();}
    void exchange(Sock out,float* src,size_t sn,Sock in,float* dst,size_t rn){
        {std::lock_guard<std::mutex> l(m);if(!done)throw std::runtime_error("sender busy");fd=out;ptr=src;bytes=sn*sizeof(float);done=false;pending=true;error=nullptr;}
        cv.notify_all();
        std::exception_ptr e;try{transfer(in,dst,rn*sizeof(float),false);}catch(...){e=std::current_exception();}
        std::unique_lock<std::mutex> l(m);cv.wait(l,[&]{return done;});
        if(error)std::rethrow_exception(error);if(e)std::rethrow_exception(e);
    }
};
float value(int rank,size_t i){return float((rank+1)*13+int(i%127)-63)/1024.f;}
float expected(size_t i){float s=0;for(int r=0;r<P;++r)s+=value(r,i);return s;}
size_t lo(size_t n,int k){return n*size_t(k)/P;}
size_t width(size_t n,int k){return lo(n,k+1)-lo(n,k);}
void reduce_tree(Links& l,V& x,V& tmp,bool star){
    int r=l.rank;
    std::vector<int> children;
    if(star){if(!r)for(int j=1;j<P;++j)children.push_back(j);}
    else for(int j:{2*r+1,2*r+2})if(j<P)children.push_back(j);
    for(int j:children){transfer(l.fd[j],tmp.data(),x.size()*4,false);for(size_t i=0;i<x.size();++i)x[i]+=tmp[i];}
    if(r){int parent=star?0:(r-1)/2;transfer(l.fd[parent],x.data(),x.size()*4,true);transfer(l.fd[parent],x.data(),x.size()*4,false);}
    for(int j:children)transfer(l.fd[j],x.data(),x.size()*4,true);
}
void ring_rs(Links& l,Sender& sender,V& x,V& tmp){
    int r=l.rank,prev=(r+P-1)%P,next=(r+1)%P;size_t n=x.size();
    for(int k=0;k<P-1;++k){
        int send_id=(r-k+P)%P,recv_id=(r-k-1+P)%P;
        size_t rn=width(n,recv_id);
        sender.exchange(l.fd[next],x.data()+lo(n,send_id),width(n,send_id),l.fd[prev],tmp.data(),rn);
        for(size_t i=0;i<rn;++i)x[lo(n,recv_id)+i]+=tmp[i];
    }
}
void ring_ag(Links& l,Sender& sender,V& x){
    int r=l.rank,prev=(r+P-1)%P,next=(r+1)%P;size_t n=x.size();
    for(int k=0;k<P-1;++k){
        int send_id=(r+1-k+P)%P,recv_id=(r-k+P)%P;
        sender.exchange(l.fd[next],x.data()+lo(n,send_id),width(n,send_id),l.fd[prev],x.data()+lo(n,recv_id),width(n,recv_id));
    }
}
// Independent FP32 arithmetic workload, fixed per rank. Not a model kernel.
float independent(const V& a){float sum=0;for(size_t i=0;i<a.size();++i)sum+=a[i]*0.125f;return sum;}
void benchmark(Links& l){
    Sender sender;
    for(size_t n:{896u,16384u,262144u}){
        V x(n),tmp(n),work(1u<<20);
        for(size_t i=0;i<work.size();++i)work[i]=value(l.rank,i);
        const float check=independent(work);
        for(const std::string mode:{"star","tree","ring","reduce_scatter","allgather","serial","overlap"}){
            for(int trial=0;trial<6;++trial){
                for(size_t i=0;i<n;++i)x[i]=value(l.rank,i);
                if(mode=="allgather"){
                    std::fill(x.begin(),x.end(),0);
                    int id=(l.rank+1)%P;for(size_t i=lo(n,id);i<lo(n,id+1);++i)x[i]=expected(i);
                }
                l.barrier();auto t=Clock::now();float result=check;
                if(mode=="star")reduce_tree(l,x,tmp,true);
                else if(mode=="tree")reduce_tree(l,x,tmp,false);
                else if(mode=="ring"){ring_rs(l,sender,x,tmp);ring_ag(l,sender,x);}
                else if(mode=="reduce_scatter")ring_rs(l,sender,x,tmp);
                else if(mode=="allgather")ring_ag(l,sender,x);
                else if(mode=="serial"){reduce_tree(l,x,tmp,true);result=independent(work);}
                else{auto task=std::async(std::launch::async,[&]{reduce_tree(l,x,tmp,true);});result=independent(work);task.get();}
                double sec=seconds(t);
                if(!std::isfinite(sec)||sec<=0||result!=check)throw std::runtime_error("timing/compute parity");
                size_t b=0,e=n;if(mode=="reduce_scatter"){int id=(l.rank+1)%P;b=lo(n,id);e=lo(n,id+1);}
                for(size_t i=b;i<e;++i)if(x[i]!=expected(i))throw std::runtime_error("collective FP32 parity "+mode);
                if(trial)std::cout<<std::setprecision(10)<<"V94_RESULT rank="<<l.rank<<" mode="<<mode<<" elements="<<n<<" trial="<<trial<<" seconds="<<sec<<std::endl;
            }
        }
    }
    l.barrier();std::cout<<"V94_COLLECTIVE_PASS rank="<<l.rank<<std::endl;
}
int main(int argc,char**argv){
#ifdef _WIN32
    WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
    try{
        if(argc!=2||std::strlen(argv[1])!=1||argv[1][0]<'0'||argv[1][0]>'4')return 2;
        {Links l(argv[1][0]-'0');benchmark(l);}
#ifdef _WIN32
        WSACleanup();
#endif
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
