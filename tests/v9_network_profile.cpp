// Calibration over the existing authenticated SSH data path; loopback only.
// Reuses the V8.5 TCP helpers and measures a persistent connection, no disk I/O.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <algorithm>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <string>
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



constexpr int PORT=28991;
constexpr size_t SMALL=896*sizeof(float),BIG=8u<<20;
constexpr int PINGS=100,REPS=3;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
double med(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
std::vector<char> payload(size_t n){std::vector<char> v(n);for(size_t i=0;i<n;++i)v[i]=char((i*31+7)%251);return v;}
int serve(){
    auto ping_payload=payload(SMALL),bulk_payload=payload(BIG);std::vector<char> rx(BIG);
    Sock listener=listen_local(PORT);std::cout<<"V91_NET_READY"<<std::endl;
    sockaddr_in peer{};socklen_t len=sizeof(peer);Sock fd=accept(listener,reinterpret_cast<sockaddr*>(&peer),&len);close_socket(listener);
    if(fd==bad||peer.sin_addr.s_addr!=htonl(INADDR_LOOPBACK))throw std::runtime_error("peer");timeout(fd);
    for(int i=0;i<PINGS;++i){transfer(fd,rx.data(),SMALL,false);if(!std::equal(ping_payload.begin(),ping_payload.end(),rx.begin()))throw std::runtime_error("ping parity");transfer(fd,rx.data(),SMALL,true);}
    for(int i=0;i<REPS;++i){transfer(fd,rx.data(),BIG,false);if(rx!=bulk_payload)throw std::runtime_error("upload parity");put(fd,uint32_t(i));if(get(fd)!=uint32_t(i))throw std::runtime_error("download request");transfer(fd,bulk_payload.data(),BIG,true);if(get(fd)!=uint32_t(i))throw std::runtime_error("download ack");}
    close_socket(fd);std::cout<<"V91_NET_SERVER_PASS"<<std::endl;return 0;
}
int client(){
    auto ping_payload=payload(SMALL),bulk_payload=payload(BIG);std::vector<char> rx(BIG);auto fd=dial(PORT);
    std::vector<double> rtt,up,down;
    for(int i=0;i<PINGS;++i){
        auto t=Clock::now();transfer(fd,ping_payload.data(),SMALL,true);transfer(fd,rx.data(),SMALL,false);
        rtt.push_back(seconds(t)*1000);if(!std::equal(ping_payload.begin(),ping_payload.end(),rx.begin()))throw std::runtime_error("ping parity");
    }
    for(int i=0;i<REPS;++i){
        auto t=Clock::now();transfer(fd,bulk_payload.data(),BIG,true);if(get(fd)!=uint32_t(i))throw std::runtime_error("upload ack");up.push_back(BIG*8.0/seconds(t)/1e6);
        t=Clock::now();put(fd,uint32_t(i));transfer(fd,rx.data(),BIG,false);down.push_back(BIG*8.0/seconds(t)/1e6);
        if(rx!=bulk_payload)throw std::runtime_error("download parity");put(fd,uint32_t(i));
    }
    close_socket(fd);std::sort(rtt.begin(),rtt.end());
    std::cout<<std::setprecision(10)<<"V91_NET_RESULT rtt_ms="<<med(rtt)<<" p95_ms="<<rtt[94]<<" remote_to_pc01_mbps="<<med(up)<<" pc01_to_remote_mbps="<<med(down)<<" ping_bytes="<<SMALL<<" bulk_bytes="<<BIG<<std::endl;
    return 0;
}
int main(int argc,char**argv){
#ifdef _WIN32
    WSADATA ws{};if(WSAStartup(MAKEWORD(2,2),&ws))return 2;
#endif
    try{
        if(argc!=2)return 2;std::string m=argv[1];
        int rc=m=="serve"?serve():m=="client"?client():2;
#ifdef _WIN32
        WSACleanup();
#endif
        return rc;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
