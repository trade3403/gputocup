// Same-payload standalone native competitor benchmark. No PyTorch or Python.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <time.h>
#ifdef BENCH_GLOO
#include <gloo/rendezvous/context.h>
#include <gloo/rendezvous/file_store.h>
#include <gloo/transport/tcp/device.h>
#include <gloo/transport/unbound_buffer.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>
#else
#include <mpi.h>
#endif
using Clock=std::chrono::steady_clock;
constexpr int warmups=2,repeats=15;
double cpu(){
    timespec t{};
    if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t))throw std::runtime_error("clock");
    return t.tv_sec+t.tv_nsec*1e-9;
}
long rss(){
    rusage r{};
    if(getrusage(RUSAGE_SELF,&r))throw std::runtime_error("rusage");
    return r.ru_maxrss;
}
void fill(std::vector<unsigned char>& a){
    std::uint32_t s=42;
    for(auto& b:a){s^=s<<13;s^=s>>17;s^=s<<5;b=static_cast<unsigned char>(s);}
}
template<class Exchange> void timed(int rank,std::size_t n,const std::string& mode,int trial,
    const std::vector<unsigned char>& a,const std::vector<unsigned char>& b,Exchange exchange){
    std::array<double,repeats> times{};double c=0;
    for(int i=0;i<warmups+repeats;i++){
        auto t=Clock::now();double start=cpu();
        exchange();
        double elapsed=std::chrono::duration<double>(Clock::now()-t).count();
        double used=cpu()-start;
        if(rank==0){
            if(a!=b)throw std::runtime_error("payload mismatch");
            if(i>=warmups){times[i-warmups]=elapsed;c+=used;}
        }
    }
    if(rank==0){
        std::sort(times.begin(),times.end());
        const double median=times[repeats/2];
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"trial\":"<<trial
            <<",\"bytes_each_direction\":"<<n<<",\"median_rtt_seconds\":"<<median
            <<",\"roundtrip_payload_mib_per_second\":"<<2.0*n/1048576/median
            <<",\"repeats\":"<<repeats<<",\"client_cpu_seconds\":"<<c
            <<",\"client_peak_rss_kib\":"<<rss()<<",\"all_roundtrips_exact\":true}"<<std::endl;
    }
}
#ifdef BENCH_GLOO
void run_gloo(int rank,std::size_t n,int trial,const std::string& dir){
    gloo::rendezvous::Context ctx(rank,2);
    ctx.setTimeout(std::chrono::seconds(60));
    auto store=std::make_shared<gloo::rendezvous::FileStore>(dir);
    gloo::transport::tcp::attr attr;
    attr.hostname="127.0.0.1";attr.ai_family=AF_INET;
    auto dev=gloo::transport::tcp::CreateDevice(attr);
    ctx.connectFullMesh(store,dev);
    std::vector<unsigned char> a(rank==0?n:0),b(n);
    if(rank==0)fill(a);
    auto send=ctx.createUnboundBuffer(rank==0?a.data():b.data(),n);
    auto recv=ctx.createUnboundBuffer(b.data(),n);
    const auto timeout=std::chrono::seconds(60);
    std::uint64_t slot=0;
    timed(rank,n,"GLOO_CPP",trial,a,b,[&]{
        if(rank==0){
            send->send(1,slot);
            if(!send->waitSend(timeout))throw std::runtime_error("Gloo send aborted");
            recv->recv(1,slot+1);
            if(!recv->waitRecv(timeout))throw std::runtime_error("Gloo recv aborted");
        }else{
            recv->recv(0,slot);
            if(!recv->waitRecv(timeout))throw std::runtime_error("Gloo recv aborted");
            send->send(0,slot+1);
            if(!send->waitSend(timeout))throw std::runtime_error("Gloo send aborted");
        }
        slot+=2;
    });
    // Final one-byte acknowledgement to avoid tearing down before the peer has finished.
    unsigned char ack=1;
    auto tail=ctx.createUnboundBuffer(&ack,1);
    if(rank==0){tail->send(1,slot);if(!tail->waitSend(timeout))throw std::runtime_error("ack");}
    else{tail->recv(0,slot);if(!tail->waitRecv(timeout))throw std::runtime_error("ack");}
}
int main(int argc,char** argv){
    try{
        if(argc!=4)throw std::runtime_error("size trial store-dir");
        auto n=std::stoull(argv[1]);int trial=std::stoi(argv[2]);
        if(!n||n>256u*1024*1024)throw std::runtime_error("size");
        pid_t p=fork();if(p<0)throw std::runtime_error("fork");
        if(p==0){try{run_gloo(1,n,trial,argv[3]);_exit(0);}catch(const std::exception& e){std::cerr<<e.what()<<"\n";_exit(1);}}
        try{run_gloo(0,n,trial,argv[3]);}
        catch(...){kill(p,SIGKILL);waitpid(p,nullptr,0);throw;}
        int status=0;
        if(waitpid(p,&status,0)!=p||!WIFEXITED(status)||WEXITSTATUS(status))throw std::runtime_error("Gloo worker failure");
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
#else
void check(int rc){if(rc!=MPI_SUCCESS)throw std::runtime_error("MPI call failed");}
int main(int argc,char** argv){
    MPI_Init(&argc,&argv);
    try{
        int rank=0,world=0;
        check(MPI_Comm_rank(MPI_COMM_WORLD,&rank));check(MPI_Comm_size(MPI_COMM_WORLD,&world));
        if(argc!=4||world!=2)throw std::runtime_error("mode size trial; two ranks");
        std::string mode=argv[1];
        if(mode!="MPI_TCP"&&mode!="MPI_UCX_TCP")throw std::runtime_error("mode");
        auto size=std::stoull(argv[2]);int trial=std::stoi(argv[3]);
        if(!size||size>256u*1024*1024)throw std::runtime_error("size");
        int n=static_cast<int>(size);
        std::vector<unsigned char> a(rank==0?size:0),b(size);
        if(rank==0)fill(a);
        check(MPI_Barrier(MPI_COMM_WORLD));
        timed(rank,size,mode,trial,a,b,[&]{
            if(rank==0){
                check(MPI_Send(a.data(),n,MPI_BYTE,1,0,MPI_COMM_WORLD));
                check(MPI_Recv(b.data(),n,MPI_BYTE,1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE));
            }else{
                check(MPI_Recv(b.data(),n,MPI_BYTE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE));
                check(MPI_Send(b.data(),n,MPI_BYTE,0,1,MPI_COMM_WORLD));
            }
        });
        check(MPI_Barrier(MPI_COMM_WORLD));
        MPI_Finalize();
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
#endif
