#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <signal.h>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <sys/sysinfo.h>
#include "auth_inventory.hpp"
#include <poll.h>
#include <thread>
#include <atomic>
#include <openssl/sha.h>
#include <openssl/evp.h>
#include "enrollment.hpp"
#include "node_state.hpp"
#include <sys/stat.h>
#include <fcntl.h>
#include <arpa/inet.h>
static std::string json_string(const std::string& s){
 std::string out="\"";const char* hex="0123456789abcdef";
 for(unsigned char c:s){if(c=='"'||c=='\\'){out+='\\';out+=char(c);}else if(c<32||c>=127){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}else out+=char(c);}return out+"\"";
}
static std::string node_list(const dashboard::Registry& registry){
 std::string out="{\"source\":\"verified_registry\",\"nodes\":[";bool first=true;
 for(const auto& v:registry.snapshot(dashboard::Clock::now())){const auto& n=v.inventory;if(!first)out+=",";first=false;
 out+="{\"id\":"+json_string(n.id)+",\"os\":"+json_string(n.os)+",\"online\":"+(v.online?"true":"false")+",\"enabled\":"+(v.enabled?"true":"false")+",\"last_seen_seconds\":"+std::to_string(v.age_seconds)+",\"cpu_threads\":"+std::to_string(n.threads)+",\"memory_total_bytes\":"+std::to_string(n.total)+",\"memory_available_bytes\":"+std::to_string(n.available)+"}";
 }return out+"]}";
}
static bool admin_authorized(const std::string& req){
 const char* token=std::getenv("GPUCPU_DASHBOARD_ADMIN_TOKEN");
 if(!token||std::string(token).size()!=64)return false;
 const std::string prefix="\r\nAuthorization: Bearer ";
 auto pos=req.find(prefix);if(pos==std::string::npos)return false;
 pos+=prefix.size();auto end=req.find("\r\n",pos);
 return end!=std::string::npos&&end-pos==64&&CRYPTO_memcmp(req.data()+pos,token,64)==0;
}
static std::string node_action(const std::string& req,dashboard::Registry& registry,std::string& status){
 if(!admin_authorized(req)){status="403 Forbidden";return "{}";}
 auto end=req.find(" HTTP/");if(end==std::string::npos){status="400 Bad Request";return "{}";}
 auto path=req.substr(16,end-16);auto slash=path.find('/');
 if(slash==std::string::npos){status="400 Bad Request";return "{}";}
 auto id=path.substr(0,slash),action=path.substr(slash+1);
 if(id.empty()||id.size()>128||id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=std::string::npos){status="400 Bad Request";return "{}";}
 bool ok=false;
 if(action=="enable")ok=registry.set_enabled(id,true);
 else if(action=="disable")ok=registry.set_enabled(id,false);
 else if(action=="remove")ok=registry.remove(id);
 else {status="404 Not Found";return "{}";}
 if(!ok){status="409 Conflict";return "{}";}
 return "{\"ok\":true}";
}
static std::string overview(const dashboard::Registry& registry){
 auto t=registry.totals(dashboard::Clock::now());
 if(!t.nodes)return R"({"source":"unconnected","nodes":null,"model":null,"tokens_per_second":null})";
 return "{\"source\":\"verified_registry\",\"nodes\":"+std::to_string(t.nodes)+",\"cpu_threads\":"+std::to_string(t.threads)+",\"memory_total_bytes\":"+std::to_string(t.total)+",\"memory_available_bytes\":"+std::to_string(t.available)+",\"model\":null,\"tokens_per_second\":null}";
}
static bool websocket_snapshot(int fd,const std::string& req,const dashboard::Registry& registry){
 const std::string header="Sec-WebSocket-Key: ";auto pos=req.find("\r\n"+header);if(pos==std::string::npos)return false;
 pos+=2+header.size();auto end=req.find("\r\n",pos);if(end==std::string::npos||end-pos!=24||req.find("Sec-WebSocket-Version: 13\r\n")==std::string::npos)return false;
 auto key=req.substr(pos,24)+"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
 unsigned char digest[SHA_DIGEST_LENGTH],encoded[32];SHA1(reinterpret_cast<const unsigned char*>(key.data()),key.size(),digest);EVP_EncodeBlock(encoded,digest,sizeof digest);
 std::string reply="HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: "+std::string(reinterpret_cast<char*>(encoded),28)+"\r\n\r\n";
 if(!dashboard::io_exact(fd,reply.data(),reply.size(),true))return false;
 auto body=overview(registry);std::string frame;frame+=char(0x81);
 if(body.size()<126)frame+=char(body.size());else{frame+=char(126);frame+=char(body.size()>>8);frame+=char(body.size()&255);}
 frame+=body;if(!dashboard::io_exact(fd,frame.data(),frame.size(),true))return false;
 char close_frame[]={char(0x88),2,3,char(232)};return dashboard::io_exact(fd,close_frame,sizeof close_frame,true);
}
static std::string local_resources(){
 struct sysinfo info{}; long cores=sysconf(_SC_NPROCESSORS_ONLN);
 if(sysinfo(&info)!=0||cores<1)return R"({"source":"linux_local","cpu_threads":null,"memory_total_bytes":null,"memory_available_bytes":null})";
 std::ifstream mem("/proc/meminfo");std::string line;unsigned long long available=0;bool found=false;
 while(std::getline(mem,line)){if(line.rfind("MemAvailable:",0)==0){std::istringstream row(line.substr(13));unsigned long long kb;std::string unit;if(row>>kb>>unit && unit=="kB"){available=kb*1024ULL;found=true;}break;}}
 auto total=static_cast<unsigned long long>(info.totalram)*info.mem_unit;
 return "{\"source\":\"linux_local\",\"cpu_threads\":"+std::to_string(cores)+",\"memory_total_bytes\":"+std::to_string(total)+",\"memory_available_bytes\":"+(found&&available<=total?std::to_string(available):"null")+"}";
}
int main(int argc,char**argv){
 if(argc!=3){std::cerr<<"usage: dashboard PORT HTML\n";return 2;}
 char* end=nullptr; long port=strtol(argv[1],&end,10);
 if(*end||port<1||port>65535)return 2;
 std::ifstream f(argv[2]); if(!f)return 2;
 std::ostringstream page;page<<f.rdbuf();
 signal(SIGPIPE,SIG_IGN);
 int s=socket(AF_INET,SOCK_STREAM,0);if(s<0)return 1;
 int yes=1;setsockopt(s,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof yes);
 sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(port);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
 if(bind(s,(sockaddr*)&a,sizeof a)||listen(s,16)){close(s);return 1;}
 dashboard::Registry registry;
 if(const char* state=std::getenv("GPUCPU_DASHBOARD_STATE_FILE")){std::string path=state;std::set<std::string> initial;if(path.empty()||!dashboard::load_node_state(path,initial))return 2;registry.configure_state(std::move(initial),[path](const auto& ids){return dashboard::save_node_state(path,ids);});}
 // Optional single enrolled peer, dedicated key; disabled by default.
 int auth=-1;std::string key,id,os;std::vector<dashboard::Enrollment> enrolled;
 if(const char* file=std::getenv("GPUCPU_ENROLLMENT_FILE")){
  if(std::getenv("GPUCPU_TEST_KEY"))return 2;
  int fd=open(file,O_RDONLY|O_NOFOLLOW|O_CLOEXEC);struct stat st{};
  if(fd<0||fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&077)||st.st_size>524288)return 2;
  std::string data;char chunk[4096];ssize_t n;while((n=read(fd,chunk,sizeof chunk))>0){data.append(chunk,n);if(data.size()>524288)return 2;}close(fd);if(n<0)return 2;
  std::istringstream rows(data);if(!dashboard::parse_enrollments(rows,enrolled))return 2;
  const char* ip=std::getenv("GPUCPU_INVENTORY_BIND");if(!ip)return 2;
  auth=socket(AF_INET,SOCK_STREAM,0);if(auth<0)return 1;
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28833);
  if(inet_pton(AF_INET,ip,&addr.sin_addr)!=1||bind(auth,(sockaddr*)&addr,sizeof addr)||listen(auth,16))return 1;
 }
 if(const char* k=std::getenv("GPUCPU_TEST_KEY")){
  const char* i=std::getenv("GPUCPU_ENROLLED_ID");const char* o=std::getenv("GPUCPU_ENROLLED_OS");const char* ip=std::getenv("GPUCPU_INVENTORY_BIND");
  if(std::string(k).size()!=64||!i||!*i||!o||(std::string(o)!="windows"&&std::string(o)!="linux")||!ip)return 2;
  key=k;id=i;os=o;auth=socket(AF_INET,SOCK_STREAM,0);if(auth<0)return 1;
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28833);
  if(inet_pton(AF_INET,ip,&addr.sin_addr)!=1||bind(auth,(sockaddr*)&addr,sizeof addr)||listen(auth,8))return 1;
 }
 std::atomic<unsigned> active{0};
 for(;;){
 registry.expire(dashboard::Clock::now());
 pollfd ready[2]={{s,POLLIN,0},{auth,POLLIN,0}};
 if(poll(ready,2,1000)<0){if(errno==EINTR)continue;std::_Exit(1);}
 if(ready[1].revents&POLLIN){
 sockaddr_in remote{};socklen_t size=sizeof remote;int peer=accept(auth,(sockaddr*)&remote,&size);
 if(peer>=0){
  dashboard::Enrollment selected{"",id,os,key};bool allowed=enrolled.empty();
  if(!allowed){char ip[INET_ADDRSTRLEN]{};if(inet_ntop(AF_INET,&remote.sin_addr,ip,sizeof ip)){auto e=dashboard::enrolled_peer(enrolled,ip);if(e){selected=*e;allowed=true;}}}
  if(!allowed||active.load()>=16)close(peer);
  else {++active;try{std::thread([peer,selected,&registry,&active]{try{dashboard::inventory_session(peer,selected.key,selected.id,selected.os,registry);}catch(...){}close(peer);--active;}).detach();}catch(...){close(peer);--active;}}
 }
 }
 if(!(ready[0].revents&POLLIN))continue;
 int c=accept(s,nullptr,nullptr);if(c<0){if(errno==EINTR)continue;std::_Exit(1);}
 timeval t{2,0};setsockopt(c,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof t);setsockopt(c,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof t);
 std::string req;char buf[1024];while(req.size()<8192&&req.find("\r\n\r\n")==std::string::npos){auto n=recv(c,buf,sizeof buf,0);if(n<=0)break;req.append(buf,n);}
 if(req.size()<=8192&&req.find("\r\n\r\n")!=std::string::npos&&req.rfind("GET /ws/overview HTTP/",0)==0){websocket_snapshot(c,req,registry);close(c);continue;}
 std::string body,type="application/json",status="200 OK";
 if(req.find("\r\n\r\n")==std::string::npos||req.size()>8192){status="400 Bad Request";body="{}";}
 else if(req.rfind("GET /api/health HTTP/",0)==0)body=registry.totals(dashboard::Clock::now()).nodes?R"({"status":"ok","cluster_connected":true})":R"({"status":"ok","cluster_connected":false})";
 else if(req.rfind("POST /api/nodes/",0)==0)body=node_action(req,registry,status);
 else if(req.rfind("GET /api/nodes HTTP/",0)==0)body=node_list(registry);
 else if(req.rfind("GET /api/overview HTTP/",0)==0)body=overview(registry);
 else if(req.rfind("GET /api/local-resources HTTP/",0)==0)body=local_resources();
 else if(req.rfind("GET / HTTP/",0)==0){type="text/html; charset=utf-8";body=page.str();}
 else {status="404 Not Found";body="{}";}
 std::string out="HTTP/1.1 "+status+"\r\nContent-Type: "+type+"\r\nContent-Length: "+std::to_string(body.size())+"\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n"+body;
 size_t sent=0;while(sent<out.size()){auto n=send(c,out.data()+sent,out.size()-sent,0);if(n<=0)break;sent+=n;}close(c);
 }
}
