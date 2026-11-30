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
#include "registry.hpp"
static std::string overview(const dashboard::Registry& registry){
 auto t=registry.totals(dashboard::Clock::now());
 if(!t.nodes)return R"({"source":"unconnected","nodes":null,"model":null,"tokens_per_second":null})";
 return "{\"source\":\"verified_registry\",\"nodes\":"+std::to_string(t.nodes)+",\"cpu_threads\":"+std::to_string(t.threads)+",\"memory_total_bytes\":"+std::to_string(t.total)+",\"memory_available_bytes\":"+std::to_string(t.available)+",\"model\":null,\"tokens_per_second\":null}";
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
 for(;;){
 registry.expire(dashboard::Clock::now());
 int c=accept(s,nullptr,nullptr);if(c<0){if(errno==EINTR)continue;return 1;}
 timeval t{2,0};setsockopt(c,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof t);setsockopt(c,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof t);
 std::string req;char buf[1024];while(req.size()<8192&&req.find("\r\n\r\n")==std::string::npos){auto n=recv(c,buf,sizeof buf,0);if(n<=0)break;req.append(buf,n);}
 std::string body,type="application/json",status="200 OK";
 if(req.find("\r\n\r\n")==std::string::npos||req.size()>8192){status="400 Bad Request";body="{}";}
 else if(req.rfind("GET /api/health HTTP/",0)==0)body=R"({"status":"ok","cluster_connected":false})";
 else if(req.rfind("GET /api/overview HTTP/",0)==0)body=overview(registry);
 else if(req.rfind("GET /api/local-resources HTTP/",0)==0)body=local_resources();
 else if(req.rfind("GET / HTTP/",0)==0){type="text/html; charset=utf-8";body=page.str();}
 else {status="404 Not Found";body="{}";}
 std::string out="HTTP/1.1 "+status+"\r\nContent-Type: "+type+"\r\nContent-Length: "+std::to_string(body.size())+"\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n"+body;
 size_t sent=0;while(sent<out.size()){auto n=send(c,out.data()+sent,out.size()-sent,0);if(n<=0)break;sent+=n;}close(c);
 }
}
