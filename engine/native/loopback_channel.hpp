#pragma once
// Linux IPv4 loopback experiment only. No authentication or encryption.
// Fixed CPU1 header with zero digest matches the round-6 plaintext benchmark.
#include <array>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>

namespace cpu_native {
using Clock=std::chrono::steady_clock;
using Header=std::array<unsigned char,52>;
inline constexpr std::size_t max_frame=256u*1024*1024;
inline constexpr std::size_t chunk=1024u*1024;
inline void put64(unsigned char* p,std::uint64_t n) {
    for(int i=7;i>=0;--i){p[i]=static_cast<unsigned char>(n);n>>=8;}
}
inline Header header(std::uint64_t seq,std::size_t n) {
    if(!n||n>max_frame||seq>=256) throw std::invalid_argument("frame limits");
    Header h{};std::memcpy(h.data(),"CPU1",4);
    put64(h.data()+4,seq);put64(h.data()+12,n);return h;
}
inline void validate(const Header& h,std::uint64_t seq,std::size_t n) {
    if(h!=header(seq,n)) throw std::runtime_error("invalid header");
}
inline void loopback(int fd) {
    for(bool peer:{false,true}) {
        sockaddr_in a{};socklen_t n=sizeof(a);
        int rc=peer?getpeername(fd,reinterpret_cast<sockaddr*>(&a),&n):
                    getsockname(fd,reinterpret_cast<sockaddr*>(&a),&n);
        if(rc||a.sin_family!=AF_INET||a.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))
            throw std::runtime_error("loopback only");
    }
    int one=1;
    if(setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one)))
        throw std::runtime_error("TCP_NODELAY");
}
inline void wait_ready(int fd,short events,Clock::time_point end) {
    for(;;) {
        auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(end-Clock::now()).count();
        if(ms<=0) throw std::runtime_error("deadline");
        pollfd p{fd,events,0};
        int rc=poll(&p,1,static_cast<int>(ms));
        if(rc>0) {
            if(p.revents&POLLNVAL) throw std::runtime_error("bad descriptor");
            return;
        }
        if(rc==0) throw std::runtime_error("deadline");
        if(errno!=EINTR) throw std::runtime_error("poll");
    }
}
inline void read_exact(int fd,unsigned char* p,std::size_t n,Clock::time_point end) {
    while(n) {
        wait_ready(fd,POLLIN,end);
        auto rc=recv(fd,p,std::min(n,chunk),MSG_DONTWAIT);
        if(rc>0){p+=rc;n-=static_cast<std::size_t>(rc);continue;}
        if(rc==0) throw std::runtime_error("truncated frame");
        if(errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR) throw std::runtime_error("recv");
    }
}
inline void write_exact(int fd,const unsigned char* p,std::size_t n,Clock::time_point end) {
    while(n) {
        wait_ready(fd,POLLOUT,end);
        auto rc=send(fd,p,std::min(n,chunk),MSG_DONTWAIT|MSG_NOSIGNAL);
        if(rc>0){p+=rc;n-=static_cast<std::size_t>(rc);continue;}
        if(rc==0||(errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR)) throw std::runtime_error("send");
    }
}
inline void write_vector(int fd,const Header& h,const unsigned char* p,std::size_t n,Clock::time_point end) {
    // Gather header plus caller-owned payload; no concatenation. Handle partial writes.
    iovec v[2]={{const_cast<unsigned char*>(h.data()),h.size()},{const_cast<unsigned char*>(p),n}};
    int first=0;
    while(first<2) {
        wait_ready(fd,POLLOUT,end);
        msghdr msg{};msg.msg_iov=v+first;msg.msg_iovlen=2-first;
        auto rc=sendmsg(fd,&msg,MSG_DONTWAIT|MSG_NOSIGNAL);
        if(rc<=0) {
            if(rc<0&&(errno==EAGAIN||errno==EWOULDBLOCK||errno==EINTR)) continue;
            throw std::runtime_error("sendmsg");
        }
        auto left=static_cast<std::size_t>(rc);
        while(first<2&&left>=v[first].iov_len){left-=v[first].iov_len;++first;}
        if(first<2&&left){v[first].iov_base=static_cast<unsigned char*>(v[first].iov_base)+left;v[first].iov_len-=left;}
    }
}
class Channel {
    int fd_;bool gather_;bool failed_=false;std::uint64_t tx_=0,rx_=0;
public:
    Channel(int fd,bool gather):fd_(fd),gather_(gather){loopback(fd_);}
    void send_frame(const unsigned char* p,std::size_t n) {
        if(failed_||!p) throw std::runtime_error("closed or null buffer");
        try {
            auto h=header(tx_,n);auto end=Clock::now()+std::chrono::seconds(60);
            if(gather_) write_vector(fd_,h,p,n,end);
            else {write_exact(fd_,h.data(),h.size(),end);write_exact(fd_,p,n,end);}
            ++tx_;
        } catch(...) {failed_=true;shutdown(fd_,SHUT_RDWR);throw;}
    }
    void receive_frame(unsigned char* p,std::size_t n) {
        if(failed_||!p) throw std::runtime_error("closed or null buffer");
        try {
            auto end=Clock::now()+std::chrono::seconds(60);Header h{};
            read_exact(fd_,h.data(),h.size(),end);validate(h,rx_,n);
            read_exact(fd_,p,n,end);++rx_;
        } catch(...) {failed_=true;shutdown(fd_,SHUT_RDWR);throw;}
    }
};
}
