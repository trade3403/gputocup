#include "../engine/native/batched_channel.hpp"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <signal.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <time.h>
using namespace cpu_native;
struct FD {
    int fd;
    explicit FD(int n):fd(n){if(n<0)throw std::runtime_error("socket");}
    ~FD(){close(fd);}
    FD(const FD&)=delete; FD& operator=(const FD&)=delete;
};
double cpu(){timespec t{};if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t))throw std::runtime_error("clock");return t.tv_sec+t.tv_nsec*1e-9;}
long rss(){rusage r{};if(getrusage(RUSAGE_SELF,&r))throw std::runtime_error("rusage");return r.ru_maxrss;}
void payload(std::vector<unsigned char>& a) {
    std::uint32_t s=42;
    for(auto& b:a){s^=s<<13;s^=s>>17;s^=s<<5;b=static_cast<unsigned char>(s);}
}
void tune(int fd,bool large){
    if(large){
        int wanted=1024*1024;
        if(setsockopt(fd,SOL_SOCKET,SO_RCVBUF,&wanted,sizeof(wanted)))
            throw std::runtime_error("set receive buffer");
    }
}
void run(std::size_t n,const std::string& mode,int trial) {
    const bool large=mode=="buffer"||mode=="both";
    const bool batch=mode=="batch"||mode=="both";
    FD listener(socket(AF_INET,SOCK_STREAM,0));
    tune(listener.fd,large);
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    if(bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))||listen(listener.fd,1))throw std::runtime_error("listen");
    socklen_t len=sizeof(addr);
    if(getsockname(listener.fd,reinterpret_cast<sockaddr*>(&addr),&len))throw std::runtime_error("getsockname");
    pid_t pid=fork();
    if(pid<0)throw std::runtime_error("fork");
    if(pid==0) {
        try {
            wait_ready(listener.fd,POLLIN,Clock::now()+std::chrono::seconds(60));
            FD fd(accept(listener.fd,nullptr,nullptr));BatchedChannel ch(fd.fd,batch);
            std::vector<unsigned char> buf(n);
            for(int i=0;i<17;i++){ch.receive_frame(buf.data(),n);ch.send_frame(buf.data(),n);}
            _exit(0);
        } catch(const std::exception& e){std::cerr<<e.what()<<"\n";_exit(1);}
    }
    try {
        FD fd(socket(AF_INET,SOCK_STREAM,0));
        tune(fd.fd,large);
        if(connect(fd.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))throw std::runtime_error("connect");
        BatchedChannel ch(fd.fd,batch);
        std::vector<unsigned char> a(n),b(n);payload(a);
        std::array<double,15> times{};double c=0;
        for(int i=0;i<17;i++){
            if(i==2)ch.reset_counters();
            auto t=Clock::now();double start=cpu();
            ch.send_frame(a.data(),n);ch.receive_frame(b.data(),n);
            double elapsed=std::chrono::duration<double>(Clock::now()-t).count();
            double used=cpu()-start;
            if(a!=b)throw std::runtime_error("payload mismatch");
            if(i>=2){times[i-2]=elapsed;c+=used;}
        }
        int status=0;
        if(waitpid(pid,&status,0)!=pid)throw std::runtime_error("waitpid");
        pid=-1;
        if(!WIFEXITED(status)||WEXITSTATUS(status))throw std::runtime_error("worker failure");
        std::sort(times.begin(),times.end());
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"trial\":"<<trial
          <<",\"bytes_each_direction\":"<<n<<",\"median_rtt_seconds\":"<<times[7]
          <<",\"roundtrip_payload_mib_per_second\":"<<2.0*n/1048576/times[7]
          <<",\"repeats\":15,\"client_wait_calls\":"<<ch.counters().waits<<",\"client_recv_calls\":"<<ch.counters().reads<<",\"client_sendmsg_calls\":"<<ch.counters().writes<<",\"client_lowat_sets\":"<<ch.counters().lowat_sets<<",\"client_received_bytes\":"<<ch.counters().received_bytes<<",\"client_effective_rcvbuf\":"<<ch.receive_buffer()<<",\"client_would_block\":"<<ch.counters().would_block<<",\"client_cpu_seconds\":"<<c<<",\"client_peak_rss_kib\":"<<rss()<<",\"all_roundtrips_exact\":true}"<<std::endl;
    } catch(...) {if(pid>0){kill(pid,SIGKILL);waitpid(pid,nullptr,0);}throw;}
}
int main(int argc,char** argv) {
    try {
        if(argc!=3)throw std::runtime_error("mode trial");
        std::string mode=argv[1];if(mode!="default"&&mode!="buffer"&&mode!="batch"&&mode!="both")throw std::runtime_error("mode");
        int trial=std::stoi(argv[2]);
        // Fresh subprocess for each size so RSS is not contaminated by earlier sizes.
        for(std::size_t n:{1024u,1048576u,8388608u,33554432u,108115920u}){
            pid_t p=fork();if(p<0)throw std::runtime_error("fork");
            if(p==0){try{run(n,mode,trial);_exit(0);}catch(const std::exception& e){std::cerr<<e.what()<<"\n";_exit(1);}}
            int s=0;if(waitpid(p,&s,0)!=p||!WIFEXITED(s)||WEXITSTATUS(s))throw std::runtime_error("size failed");
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
