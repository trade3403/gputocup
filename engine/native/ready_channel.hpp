#pragma once
// Experimental loopback transport: compare poll-before-I/O and I/O-first.
// Same CPU1 framing and bounded deadlines; no encryption or authentication.
#include "loopback_channel.hpp"
namespace cpu_native {
struct IOCounters {
    std::uint64_t waits=0,reads=0,writes=0,would_block=0;
};
class ReadyChannel {
    int fd_;bool first_;bool failed_=false;
    std::uint64_t tx_=0,rx_=0;
    IOCounters counts_{};
    void check(Clock::time_point end) {
        if(Clock::now()>=end) throw std::runtime_error("deadline");
    }
    void wait(short events,Clock::time_point end) {
        ++counts_.waits;
        wait_ready(fd_,events,end);
    }
    void before(short events,Clock::time_point end) {
        check(end);
        if(!first_) wait(events,end);
    }
    void again(short events,Clock::time_point end,int error) {
        if(error==EINTR)return;
        if(error!=EAGAIN&&error!=EWOULDBLOCK)throw std::runtime_error("socket I/O");
        ++counts_.would_block;
        if(first_)wait(events,end);
    }
    void read(unsigned char* dst,std::size_t n,Clock::time_point end) {
        while(n){
            before(POLLIN,end);
            ++counts_.reads;
            auto rc=recv(fd_,dst,std::min(n,chunk),MSG_DONTWAIT);
            if(rc>0){dst+=rc;n-=static_cast<std::size_t>(rc);}
            else if(rc==0)throw std::runtime_error("truncated frame");
            else again(POLLIN,end,errno);
        }
    }
    void send_parts(const Header& h,const unsigned char* p,std::size_t n,Clock::time_point end) {
        iovec v[2]={{const_cast<unsigned char*>(h.data()),h.size()},{const_cast<unsigned char*>(p),n}};
        int i=0;
        while(i<2){
            before(POLLOUT,end);
            msghdr msg{};msg.msg_iov=v+i;msg.msg_iovlen=2-i;
            ++counts_.writes;
            auto rc=sendmsg(fd_,&msg,MSG_DONTWAIT|MSG_NOSIGNAL);
            if(rc<0){again(POLLOUT,end,errno);continue;}
            if(rc==0)throw std::runtime_error("no send progress");
            auto consumed=static_cast<std::size_t>(rc);
            while(i<2&&consumed>=v[i].iov_len){consumed-=v[i].iov_len;++i;}
            if(i<2&&consumed){v[i].iov_base=static_cast<unsigned char*>(v[i].iov_base)+consumed;v[i].iov_len-=consumed;}
        }
    }
    void fail(){failed_=true;shutdown(fd_,SHUT_RDWR);}
public:
    ReadyChannel(int fd,bool first):fd_(fd),first_(first){loopback(fd_);}
    ReadyChannel(const ReadyChannel&)=delete;
    ReadyChannel& operator=(const ReadyChannel&)=delete;
    IOCounters counters()const{return counts_;}
    void reset_counters(){counts_={};}
    bool failed()const{return failed_;}
    void send_frame(const unsigned char* p,std::size_t n,std::chrono::milliseconds timeout=std::chrono::seconds(60)){
        if(failed_||!p)throw std::runtime_error("failed or null buffer");
        try{
            if(timeout.count()<=0||timeout>std::chrono::seconds(60))throw std::invalid_argument("timeout");
            auto h=header(tx_,n);
            send_parts(h,p,n,Clock::now()+timeout);++tx_;
        }catch(...){fail();throw;}
    }
    void receive_frame(unsigned char* p,std::size_t n,std::chrono::milliseconds timeout=std::chrono::seconds(60)){
        if(failed_||!p)throw std::runtime_error("failed or null buffer");
        try{
            if(timeout.count()<=0||timeout>std::chrono::seconds(60))throw std::invalid_argument("timeout");
            auto end=Clock::now()+timeout;Header h{};
            read(h.data(),h.size(),end);validate(h,rx_,n);
            read(p,n,end);++rx_;
        }catch(...){fail();throw;}
    }
};
}
