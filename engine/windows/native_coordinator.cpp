#include "registered_plan.hpp"
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/crypto.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <array>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <thread>
#include <atomic>
#include <fstream>
#include <filesystem>
#include <openssl/sha.h>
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
 struct Session{int fd;std::string a,b;};std::vector<Session> sessions;
 bool distribute=std::getenv("GPUCPU_DISTRIBUTE")!=nullptr;
 if(distribute&&count<2)return 2;
 std::atomic<bool> stop{false};
 struct Discovery {std::atomic<bool>& stop;std::thread thread;~Discovery(){stop=true;if(thread.joinable())thread.join();}} discovery{stop,{}};
 if(distribute)discovery.thread=std::thread([&]{
 Socket udp{socket(AF_INET,SOCK_DGRAM,0)};sockaddr_in local{};local.sin_family=AF_INET;local.sin_port=htons(28832);local.sin_addr.s_addr=htonl(INADDR_ANY);
 timeval tv{1,0};if(udp.fd<0||bind(udp.fd,reinterpret_cast<sockaddr*>(&local),sizeof(local))||setsockopt(udp.fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv)))return;
 while(!stop){char buf[128];sockaddr_in peer{};socklen_t len=sizeof(peer);auto n=recvfrom(udp.fd,buf,sizeof(buf),0,reinterpret_cast<sockaddr*>(&peer),&len);
 if(n>0&&std::string(buf,n)=="GPUCPU_DISCOVER/1"){const std::string offer="GPUCPU_OFFER/1";sendto(udp.fd,offer.data(),offer.size(),0,reinterpret_cast<sockaddr*>(&peer),len);}}
 });
 std::cout<<"READY"<<std::endl;
 for(size_t i=0;i<count;++i){
 sockaddr_in peer{};socklen_t size=sizeof(peer);Socket conn{accept(listener.fd,reinterpret_cast<sockaddr*>(&peer),&size)};if(conn.fd<0)return 2;
 int nd=1;setsockopt(conn.fd,IPPROTO_TCP,TCP_NODELAY,&nd,sizeof(nd));
 timeval tv{distribute?1200:5,0};if(setsockopt(conn.fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv))||setsockopt(conn.fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv)))return 2;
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
 if(distribute){sessions.push_back({conn.fd,a,b});conn.fd=-1;}
 std::cout<<"NATIVE_REGISTER_PASS cpu="<<node.cores<<" available="<<node.available<<std::endl;
 }
 if(const char* v=std::getenv("GPUCPU_PLAN_MODEL");v&&std::string(v)=="1"){
 constexpr uint64_t D=896,K=2,A=64,F=4864;
 std::vector<NodeProfile> profiles(count);
 for(size_t i=0;i<count;++i){auto& p=profiles[i];p.fixed=(i==0?151936ULL*D*4:0)+(256ULL<<20);p.fixed_ms=0;p.layer_bytes.assign(24,4ULL*(2*D*D+2*K*A*D+3*D*F+4*D+2*K*A)+2*K*A*64*4);p.layer_ms.assign(24,1.0);}
 auto assignments=plan_registered(nodes,profiles,std::vector<double>(count-1,0.5));
 if(distribute){
 for(size_t i=0;i<count;++i){
 auto& s=sessions[i];std::string manifest=std::to_string(i);
 for(size_t j=0;j<count;++j)manifest+=" "+nodes[j].id+" "+std::to_string(assignments[j].end);
 uint32_t len=htonl(manifest.size());io(s.fd,&len,4,true);io(s.fd,manifest.data(),manifest.size(),true);put(s.fd,proof(key,"assignment",s.a,s.b+manifest));
 std::vector<std::filesystem::path> files;
 for(auto& entry:std::filesystem::directory_iterator("results/qwen")){
 auto name=entry.path().filename().string();bool selected=name=="config.txt";
 for(size_t l=assignments[i].begin;l<assignments[i].end;++l)if(name.rfind("model.layers."+std::to_string(l)+".",0)==0)selected=true;
 if(i==0&&(name=="tokens.txt"||name=="model.embed_tokens.weight.bin"||name=="model.norm.weight.bin"||name.rfind("ref",0)==0))selected=true;
 if(selected&&entry.is_regular_file())files.push_back(entry.path());
 }
 std::sort(files.begin(),files.end());
 std::cout<<"WEIGHTS_BEGIN rank="<<i<<" files="<<files.size()<<std::endl;
 uint32_t n=htonl(files.size());io(s.fd,&n,4,true);
 for(auto& path:files){
 auto name=path.filename().string();auto bytes=std::filesystem::file_size(path);
 std::ifstream in(path,std::ios::binary);SHA256_CTX ctx;SHA256_Init(&ctx);std::array<char,65536> buf{};
 while(in.read(buf.data(),buf.size())||in.gcount())SHA256_Update(&ctx,buf.data(),in.gcount());
 Mac digest{};SHA256_Final(digest.data(),&ctx);in.clear();in.seekg(0);
 std::string meta=name+" "+std::to_string(bytes);uint32_t m=htonl(meta.size());io(s.fd,&m,4,true);io(s.fd,meta.data(),meta.size(),true);put(s.fd,digest);put(s.fd,proof(key,"weight",s.a,s.b+meta+std::string(reinterpret_cast<char*>(digest.data()),32)));
 char need;io(s.fd,&need,1,false);if(need==1){while(in.read(buf.data(),buf.size())||in.gcount())io(s.fd,buf.data(),in.gcount(),true);}else if(need!=0)return 3;
 char ok;io(s.fd,&ok,1,false);if(ok!=1)return 3;
 std::cout<<"WEIGHT_ACK rank="<<i<<" "<<name<<" bytes="<<bytes<<" downloaded="<<int(need)<<std::endl;
 }
 std::cout<<"WEIGHTS_READY "<<i<<std::endl;
 }
 for(size_t i=count;i-->0;){auto& s=sessions[i];put(s.fd,proof(key,"start",s.a,s.b));close(s.fd);}
 }
 for(const auto& a:assignments)std::cout<<"ASSIGN "<<a.id<<" "<<a.rank<<" "<<a.begin<<" "<<a.end<<std::endl;
 }
 return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
