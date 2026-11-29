#pragma once
// Linux loopback experiment: bounded TCP receive buffer and low-water batching.
// Same CPU1 framing and bounded deadlines; no encryption or authentication.
#include "loopback_channel.hpp"
namespace cpu_native {
struct BatchCounters {
    std::uint64_t waits=0,reads=0,writes=0,would_block=0,lowat_sets=0,received_bytes=0;
};
class BatchedChannel {
    int fd_;bool batch_;bool failed_=false;
    int effective_rcvbuf_=0,lowat_=1;
    std::uint64_t tx_=0,rx_=0;
    BatchCounters counts_{};
    void check(Clock::time_point end) {
        if(Clock::now()>=end) throw std::runtime_error("deadline");
    }
    void wait(short events,Clock::time_point end) {
        ++counts_.waits;
        wait_ready(fd_,events,end);
    }
    void before(short events,Clock::time_point end) {
        check(end);
        wait(events,end);
    }
    void again(short events,Clock::time_point end,int error) {
        if(error==EINTR)return;
        if(error!=EAGAIN&&error!=EWOULDBLOCK)throw std::runtime_error("socket I/O");
        ++counts_.would_block;
        (void)events;(void)end;
    }
    void set_lowat(int n){
        if(n==lowat_)return;
        if(setsockopt(fd_,SOL_SOCKET,SO_RCVLOWAT,&n,sizeof(n)))throw std::runtime_error("SO_RCVLOWAT");
        lowat_=n;++counts_.lowat_sets;
    }
    void read(unsigned char* dst,std::size_t n,Clock::time_point end) {
        while(n){
            // Cap the threshold by remaining bytes and a conservative fraction of
            // the reported socket buffer; no threshold above 64 KiB.
            const auto cap=static_cast<std::size_t>(std::max(1,std::min(65536,effective_rcvbuf_/4)));
            set_lowat(batch_?static_cast<int>(std::min(n,cap)):1);
            before(POLLIN,end);
            ++counts_.reads;
            auto rc=recv(fd_,dst,std::min(n,chunk),MSG_DONTWAIT);
            if(rc>0){dst+=rc;n-=static_cast<std::size_t>(rc);counts_.received_bytes+=static_cast<std::uint64_t>(rc);}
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
    BatchedChannel(int fd,bool batch):fd_(fd),batch_(batch){
        loopback(fd_);
        socklen_t n=sizeof(effective_rcvbuf_);
        if(getsockopt(fd_,SOL_SOCKET,SO_RCVBUF,&effective_rcvbuf_,&n)||effective_rcvbuf_<=0)
            throw std::runtime_error("SO_RCVBUF");
        n=sizeof(lowat_);
        if(getsockopt(fd_,SOL_SOCKET,SO_RCVLOWAT,&lowat_,&n))throw std::runtime_error("SO_RCVLOWAT");
        set_lowat(1);
    }
    int receive_buffer()const{return effective_rcvbuf_;}
    BatchedChannel(const BatchedChannel&)=delete;
    BatchedChannel& operator=(const BatchedChannel&)=delete;
    BatchCounters counters()const{return counts_;}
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
            read(p,n,end);set_lowat(1);++rx_;
        }catch(...){fail();throw;}
    }
};
}
