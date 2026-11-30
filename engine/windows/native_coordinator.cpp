#include "registered_plan.hpp"
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/crypto.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <array>
#include <cstdlib>
#include <iostream>
#include <cstring>
using namespace cpu_native;
using Mac=std::array<unsigned char,32>;
struct Socket{int fd;~Socket(){if(fd>=0)close(fd);}};
void io(int fd,void* data,size_t n,bool send_data){
 auto p=static_cast<char*>(data);while(n){auto k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<=0)throw std::runtime_error("transfer");p+=k;n-=k;}}
Mac proof(const std::string& key,const std::string& role,const std::string& a,const std::string& b){
 auto msg="GPUCPU/1 "+role+" "+a+b;Mac m{};unsigned len=0;
 if(!HMAC(EVP_sha256(),key.data(),int(key.size()),reinterpret_cast<const unsigned char*>(msg.data()),msg.size(),m.data(),&len)||len!=32)throw std::runtime_error("HMAC");return m;}
void put(int fd,Mac m){io(fd,m.data(),m.size(),true);}
bool verify(int fd,const Mac& expected){Mac m{};io(fd,m.data(),m.size(),false);return CRYPTO_memcmp(m.data(),expected.data(),32)==0;}
int main(){try{
 const char* k=std::getenv("GPUCPU_TEST_KEY");if(!k||std::strlen(k)!=64)return 2;std::string key(k);
 const char* host=std::getenv("GPUCPU_TEST_BIND");if(!host)host="127.0.0.1";
 Socket listener{socket(AF_INET,SOCK_STREAM,0)};sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28833);
 if(listener.fd<0||inet_pton(AF_INET,host,&addr.sin_addr)!=1||addr.sin_addr.s_addr==htonl(INADDR_ANY)||bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))||listen(listener.fd,4))return 2;
 size_t count=1; if(const char* v=std::getenv("GPUCPU_EXPECT_NODES")){count=std::stoul(v);if(!count||count>24)return 2;}
 std::vector<RegisteredNode> nodes;
 std::cout<<"READY"<<std::endl;
 for(size_t i=0;i<count;++i){
 sockaddr_in peer{};socklen_t size=sizeof(peer);Socket conn{accept(listener.fd,reinterpret_cast<sockaddr*>(&peer),&size)};if(conn.fd<0)return 2;
 timeval tv{5,0};if(setsockopt(conn.fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv))||setsockopt(conn.fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv)))return 2;
 std::string a(32,0),b(32,0);io(conn.fd,a.data(),32,false);if(RAND_bytes(reinterpret_cast<unsigned char*>(b.data()),32)!=1)return 2;
 io(conn.fd,b.data(),32,true);put(conn.fd,proof(key,"server",a,b));
 unsigned char ack=verify(conn.fd,proof(key,"worker",a,b));io(conn.fd,&ack,1,true);if(!ack)return 3;
 unsigned char length=0;io(conn.fd,&length,1,false);if(!length||length>128)return 3;
 std::string payload(length,0);io(conn.fd,payload.data(),length,false);if(!verify(conn.fd,proof(key,"inventory",a,b+payload)))return 3;
 char ip[INET_ADDRSTRLEN]{};if(!inet_ntop(AF_INET,&peer.sin_addr,ip,sizeof(ip)))return 3;
 auto node=parse_registered_inventory(ip,payload);if(node.cores>4096||node.total>(1ULL<<60))return 3;
 for(const auto& old:nodes)if(old.id==node.id)return 3;
 nodes.push_back(node);
 put(conn.fd,proof(key,"receipt",a,b+payload));
 std::cout<<"NATIVE_REGISTER_PASS cpu="<<node.cores<<" available="<<node.available<<std::endl;
 }
 if(const char* v=std::getenv("GPUCPU_PLAN_MODEL");v&&std::string(v)=="1"){
 constexpr uint64_t D=896,K=2,A=64,F=4864;
 std::vector<NodeProfile> profiles(count);
 for(size_t i=0;i<count;++i){auto& p=profiles[i];p.fixed=(i==0?151936ULL*D*4:0)+(256ULL<<20);p.fixed_ms=0;p.layer_bytes.assign(24,4ULL*(2*D*D+2*K*A*D+3*D*F+4*D+2*K*A)+2*K*A*64*4);p.layer_ms.assign(24,1.0);}
 auto assignments=plan_registered(nodes,profiles,std::vector<double>(count-1,0.5));
 for(const auto& a:assignments)std::cout<<"ASSIGN "<<a.id<<" "<<a.rank<<" "<<a.begin<<" "<<a.end<<std::endl;
 }
 return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
