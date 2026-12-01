// Linux worker for the same GPUCPU/1 control and FP32 model protocol as Windows.
#include "model_cache.hpp"
#include "../native/fp32_fused_decode.hpp"
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <sys/socket.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <memory>
#include <set>
#include <thread>
#include <chrono>
int mixed_model_main(int,char**);
namespace {
using Mac=std::array<unsigned char,32>;
struct Socket {int fd=-1; ~Socket(){if(fd>=0)close(fd);} };
void io(int fd,void* data,size_t n,bool send_data){
 auto p=static_cast<char*>(data);
 while(n){auto k=send_data?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);
 if(k<0&&errno==EINTR)continue;
 if(k<=0)throw std::runtime_error("control transfer errno="+std::to_string(errno));
 p+=k;n-=size_t(k);}
}
Mac proof(const std::string& key,const std::string& role,const std::string& a,const std::string& b,const std::string& payload=""){
 auto msg="GPUCPU/1 "+role+" "+a+b+payload;Mac out{};unsigned n=0;
 if(!HMAC(EVP_sha256(),key.data(),int(key.size()),reinterpret_cast<const unsigned char*>(msg.data()),msg.size(),out.data(),&n)||n!=32)throw std::runtime_error("HMAC");
 return out;
}
bool equal(const Mac& a,const Mac& b){return CRYPTO_memcmp(a.data(),b.data(),a.size())==0;}
bool verify_file(const std::filesystem::path& path,const Mac& expected){
 std::ifstream in(path,std::ios::binary);if(!in)return false;
 std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
 if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)return false;
 std::array<char,65536> buf{};
 while(in.read(buf.data(),buf.size())||in.gcount())if(EVP_DigestUpdate(ctx.get(),buf.data(),size_t(in.gcount()))!=1)return false;
 Mac out{};unsigned n=0;
 return in.eof()&&!in.bad()&&EVP_DigestFinal_ex(ctx.get(),out.data(),&n)==1&&n==32&&equal(out,expected);
}
std::string inventory(){
 long cores=sysconf(_SC_NPROCESSORS_ONLN);
 std::ifstream f("/proc/meminfo");std::string line;uint64_t total=0,available=0;
 while(std::getline(f,line)){std::istringstream s(line);std::string name,unit;uint64_t n;
 if(s>>name>>n>>unit&&unit=="kB"){
 if(name=="MemTotal:")total=n*1024;
 if(name=="MemAvailable:")available=n*1024;}}
 if(cores<=0||!total||!available||available>total)throw std::runtime_error("inventory unavailable");
 std::cout<<"logical_cpus="<<cores<<" physical_bytes="<<total<<" available_bytes="<<available<<std::endl;
 return std::to_string(cores)+" "+std::to_string(total)+" "+std::to_string(available);
}
std::string discover(){
 Socket s{socket(AF_INET,SOCK_DGRAM,0)};if(s.fd<0)throw std::runtime_error("UDP socket");
 int yes=1;timeval tv{3,0};
 if(setsockopt(s.fd,SOL_SOCKET,SO_BROADCAST,&yes,sizeof(yes))||setsockopt(s.fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv)))throw std::runtime_error("UDP options");
 sockaddr_in dst{};dst.sin_family=AF_INET;dst.sin_port=htons(28832);dst.sin_addr.s_addr=htonl(INADDR_BROADCAST);
 if(const char* target=std::getenv("GPUCPU_DISCOVERY_TARGET");target&&inet_pton(AF_INET,target,&dst.sin_addr)!=1)throw std::runtime_error("discovery IPv4");
 std::string q="GPUCPU_DISCOVER/1";
 if(sendto(s.fd,q.data(),q.size(),0,reinterpret_cast<sockaddr*>(&dst),sizeof(dst))!=ssize_t(q.size()))throw std::runtime_error("UDP send");
 char buf[128];sockaddr_in peer{};socklen_t n=sizeof(peer);
 auto len=recvfrom(s.fd,buf,sizeof(buf),0,reinterpret_cast<sockaddr*>(&peer),&n);
 if(len<=0||peer.sin_port!=htons(28832)||std::string(buf,len)!="GPUCPU_OFFER/1")throw std::runtime_error("discovery response");
 char ip[INET_ADDRSTRLEN]{};if(!inet_ntop(AF_INET,&peer.sin_addr,ip,sizeof(ip)))throw std::runtime_error("discovery address");
 std::cout<<"DISCOVERY_PASS candidate="<<ip<<" (unverified)"<<std::endl;return ip;
}
int join(const std::string& host,bool model){
 const char* k=std::getenv("GPUCPU_TEST_KEY");if(!k||std::string(k).size()!=64)throw std::runtime_error("64-character enrollment key required");
 std::string key(k),a(32,0),b(32,0);
 if(RAND_bytes(reinterpret_cast<unsigned char*>(a.data()),32)!=1)throw std::runtime_error("nonce");
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28833);
 if(inet_pton(AF_INET,host.c_str(),&addr.sin_addr)!=1||addr.sin_addr.s_addr==htonl(INADDR_ANY))throw std::runtime_error("coordinator IPv4");
 Socket s;
 for(int i=0;i<60;++i){s.fd=socket(AF_INET,SOCK_STREAM,0);if(s.fd<0)throw std::runtime_error("socket");
 if(!connect(s.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))break;
 close(s.fd);s.fd=-1;std::this_thread::sleep_for(std::chrono::milliseconds(500));}
 if(s.fd<0)throw std::runtime_error("coordinator unavailable");
 int nd=1;timeval tv{model?1200:5,0};
 if(setsockopt(s.fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv))||setsockopt(s.fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv))||setsockopt(s.fd,IPPROTO_TCP,TCP_NODELAY,&nd,sizeof(nd)))throw std::runtime_error("socket options");
 auto read=[&](char* p,size_t n){io(s.fd,p,n,false);return true;};
 auto write=[&](const void* p,size_t n){io(s.fd,const_cast<void*>(p),n,true);};
 auto check=[&](const std::string& role,const std::string& payload=""){Mac got{};read(reinterpret_cast<char*>(got.data()),32);if(!equal(got,proof(key,role,a,b,payload)))throw std::runtime_error("invalid "+role+" authentication");};
 auto sign=[&](const std::string& role,const std::string& payload=""){auto tag=proof(key,role,a,b,payload);write(tag.data(),tag.size());};
 write(a.data(),32);read(b.data(),32);check("server");sign("worker");
 char ack=0;read(&ack,1);if(ack!=1)throw std::runtime_error("auth rejected");
 auto inv=inventory();unsigned char n=static_cast<unsigned char>(inv.size());write(&n,1);write(inv.data(),inv.size());sign("inventory",inv);check("receipt",inv);
 std::cout<<"INVENTORY_PASS"<<std::endl;if(!model)return 0;
 auto num=[&](){uint32_t n;read(reinterpret_cast<char*>(&n),4);return ntohl(n);};
 auto string=[&](){auto n=num();if(!n||n>4096)throw std::runtime_error("manifest length");std::string v(n,0);read(v.data(),n);return v;};
 auto manifest=string();check("assignment",manifest);
 std::istringstream in(manifest);size_t rank,end,prev=0;std::string ip;
 if(!(in>>rank))throw std::runtime_error("rank");
 std::vector<std::string> args{"model",std::to_string(rank)},ips;std::set<std::string> unique;
 while(in>>ip){in_addr addr{};if(!(in>>end)||inet_pton(AF_INET,ip.c_str(),&addr)!=1||addr.s_addr==htonl(INADDR_ANY)||!unique.insert(ip).second||end<=prev||end>24||ips.size()>=24)throw std::runtime_error("assignment");ips.push_back(ip);args.push_back(std::to_string(end));prev=end;}
 if(!in.eof()||rank>=ips.size()||ips.size()<2||prev!=24)throw std::runtime_error("assignment bounds");
 auto count=num();if(!count||count>400)throw std::runtime_error("file count");
 std::cout<<"ASSIGNMENT_PASS rank="<<rank<<" files="<<count<<std::endl;
 auto root=cpu_native::fs::path("results/qwen");std::set<std::string> names;
 for(uint32_t i=0;i<count;++i){
 auto meta=string();Mac digest{};read(reinterpret_cast<char*>(digest.data()),32);check("weight",meta+std::string(reinterpret_cast<char*>(digest.data()),32));
 std::istringstream fields(meta);std::string name,extra;uint64_t bytes;
 if(!(fields>>name>>bytes)||(fields>>extra)||!cpu_native::valid_weight_name(name)||!names.insert(name).second||!bytes||bytes>(1ULL<<34))throw std::runtime_error("weight metadata");
 auto verify=[&](const cpu_native::fs::path& path){return verify_file(path,digest);};
 auto dest=root/name;char need=!(cpu_native::fs::is_regular_file(dest)&&!cpu_native::fs::is_symlink(dest)&&cpu_native::fs::file_size(dest)==bytes&&verify(dest));
 write(&need,1);if(need)cpu_native::cache_weight(root,name,bytes,read,verify);
 char ok=1;write(&ok,1);
 std::cout<<"WEIGHT_READY "<<i+1<<"/"<<count<<" "<<name<<" bytes="<<bytes<<" downloaded="<<int(need)<<std::endl;
 }
 check("start");close(s.fd);s.fd=-1;
 for(size_t i=0;i<ips.size();++i)if(setenv(("GPUCPU_NODE_"+std::to_string(i)).c_str(),ips[i].c_str(),1))throw std::runtime_error("endpoint environment");
 std::vector<char*> argv;for(auto& arg:args)argv.push_back(arg.data());
 std::cout<<"LINUX_NATIVE_AUTO_MODEL_START"<<std::endl;
 int rc=mixed_model_main(int(argv.size()),argv.data());
 if(!rc)std::cout<<"LINUX_NATIVE_AUTO_MODEL_PASS"<<std::endl;
 return rc;
}
}
#ifdef GPUCPU_EMBED_V98
int v98_worker_main(int,char**);
#endif
int main(int argc,char** argv){try{
#ifdef GPUCPU_EMBED_V98
 if(argc>=2&&std::string(argv[1])=="--v98-model")return v98_worker_main(argc-1,argv+1);
#endif
 if(argc==2&&std::string(argv[1])=="--self-test"){
 inventory();std::vector<float> a(4096,1),w(4096,2),c(4096);
 cpu_native::strict_decode_fused({64,64,64},a.data(),w.data(),c.data());
 for(float x:c)if(x!=128)return 3;
 std::cout<<"LINUX_NATIVE_SELF_TEST_PASS"<<std::endl;return 0;}
 if(argc==3&&std::string(argv[1])=="--inventory-test")return join(argv[2],false);
 if(argc==3&&std::string(argv[1])=="--auto-model")return join(argv[2],true);
 if(argc==2&&std::string(argv[1])=="--auto-join-model")return join(discover(),true);
 std::cerr<<"usage: linux_worker --self-test | --inventory-test HOST | --auto-model HOST | --auto-join-model"<<std::endl;return 2;
 }catch(const std::exception& e){std::cerr<<"LINUX_WORKER_ERROR "<<e.what()<<std::endl;return 1;}}
