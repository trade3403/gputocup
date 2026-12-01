#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib,"ws2_32.lib")
#include <bcrypt.h>
#include <intrin.h>
#include <cstdlib>
#pragma comment(lib,"bcrypt.lib")
#include <array>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <sstream>
#include "model_cache.hpp"
#ifdef GPUCPU_EMBED_MIXED
int mixed_model_main(int,char**);
#endif
#include "../native/fp32_fused_decode.hpp"
int register_local(const std::string& msg){
 WSADATA w{};if(WSAStartup(MAKEWORD(2,2),&w))return 4;
 SOCKET fd=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
 sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(28831);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
 DWORD timeout=5000;setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
 int rc=5;
 if(fd!=INVALID_SOCKET&&connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))==0){
 size_t off=0;while(off<msg.size()){int n=send(fd,msg.data()+off,int(msg.size()-off),0);if(n<=0)break;off+=n;}
 if(off==msg.size()){std::string reply;char c;while(reply.size()<64&&recv(fd,&c,1,0)==1){reply+=c;if(c=='\n')break;}if(reply=="REGISTERED\n"){std::cout<<"REGISTER_PASS\n";rc=0;}}
 }
 if(fd!=INVALID_SOCKET)closesocket(fd);WSACleanup();return rc;
}
int discover(bool local,std::string* candidate=nullptr){
 WSADATA w{};if(WSAStartup(MAKEWORD(2,2),&w))return 6;
 SOCKET fd=socket(AF_INET,SOCK_DGRAM,IPPROTO_UDP);
 if(fd==INVALID_SOCKET){WSACleanup();return 6;}
 BOOL yes=TRUE;DWORD timeout=3000;
 setsockopt(fd,SOL_SOCKET,SO_BROADCAST,reinterpret_cast<const char*>(&yes),sizeof(yes));
 setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
 sockaddr_in dst{};dst.sin_family=AF_INET;dst.sin_port=htons(28832);
 dst.sin_addr.s_addr=htonl(local?INADDR_LOOPBACK:INADDR_BROADCAST);
 if(!local){char target[64]{};if(GetEnvironmentVariableA("GPUCPU_DISCOVERY_TARGET",target,sizeof(target))&&inet_pton(AF_INET,target,&dst.sin_addr)!=1){closesocket(fd);WSACleanup();return 7;}}
 const std::string query="GPUCPU_DISCOVER/1";
 int rc=7;
 if(sendto(fd,query.data(),int(query.size()),0,reinterpret_cast<sockaddr*>(&dst),sizeof(dst))==int(query.size())){
 char buf[128]{};sockaddr_in peer{};int len=sizeof(peer);
 int n=recvfrom(fd,buf,sizeof(buf),0,reinterpret_cast<sockaddr*>(&peer),&len);
 if(n>0&&std::string(buf,n)=="GPUCPU_OFFER/1"&&peer.sin_port==htons(28832)){
 char ip[INET_ADDRSTRLEN]{};if(inet_ntop(AF_INET,&peer.sin_addr,ip,sizeof(ip))){
 if(candidate)*candidate=ip;
 std::cout<<"DISCOVERY_PASS candidate="<<ip<<" (unverified)\n";rc=0;}
 }
 }
 closesocket(fd);WSACleanup();return rc;
}
bool hmac(const std::string& key,const std::string& msg,std::array<unsigned char,32>& out){
 BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;
 if(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,BCRYPT_ALG_HANDLE_HMAC_FLAG)<0)return false;
 bool ok=BCryptCreateHash(alg,&hash,nullptr,0,reinterpret_cast<PUCHAR>(const_cast<char*>(key.data())),ULONG(key.size()),0)>=0;
 if(ok)ok=BCryptHashData(hash,reinterpret_cast<PUCHAR>(const_cast<char*>(msg.data())),ULONG(msg.size()),0)>=0;
 if(ok)ok=BCryptFinishHash(hash,out.data(),ULONG(out.size()),0)>=0;
 if(hash)BCryptDestroyHash(hash);BCryptCloseAlgorithmProvider(alg,0);return ok;
}
bool random_nonce(std::string& nonce){
 std::array<unsigned char,32> bytes{};
 if(BCryptGenRandom(nullptr,bytes.data(),ULONG(bytes.size()),BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0)return false;
 nonce.assign(reinterpret_cast<const char*>(bytes.data()),bytes.size());return true;
}
bool equal_mac(const std::array<unsigned char,32>& a,const std::array<unsigned char,32>& b){
 unsigned char diff=0;for(size_t i=0;i<a.size();++i)diff|=a[i]^b[i];return diff==0;
}
bool transfer(SOCKET fd,char* p,int len,bool sending){
 while(len>0){int n=sending?send(fd,p,len,0):recv(fd,p,len,0);if(n<=0)return false;p+=n;len-=n;}return true;
}
#ifdef GPUCPU_EMBED_MIXED
int receive_model(SOCKET fd,const std::string& key,const std::string& a,const std::string& b){
 using namespace cpu_native;
 auto read=[&](char* p,size_t n){return transfer(fd,p,int(n),false);};
 auto check=[&](const std::string& role,const std::string& payload){std::array<unsigned char,32> got{},want{};return read(reinterpret_cast<char*>(got.data()),32)&&hmac(key,"GPUCPU/1 "+role+" "+a+b+payload,want)&&equal_mac(got,want);};
 auto number=[&](){uint32_t n;if(!read(reinterpret_cast<char*>(&n),4))throw std::runtime_error("number");return ntohl(n);};
 auto string=[&](){auto n=number();if(!n||n>4096)throw std::runtime_error("manifest length");std::string s(n,0);if(!read(s.data(),n))throw std::runtime_error("manifest");return s;};
 try{
 auto manifest=string();if(!check("assignment",manifest))return 21;
 std::istringstream in(manifest);size_t rank,end,prev=0;std::string ip; if(!(in>>rank))return 21;
 std::vector<std::string> args{"model",std::to_string(rank)},ips;
 while(in>>ip>>end){in_addr addr{};if(inet_pton(AF_INET,ip.c_str(),&addr)!=1||end<=prev||end>24||ips.size()>=24)return 21;ips.push_back(ip);args.push_back(std::to_string(end));prev=end;}
 if(!in.eof()||rank>=ips.size()||ips.size()<2||prev!=24)return 21;
 auto count=number();if(!count||count>400)return 21;
 std::cout<<"ASSIGNMENT_PASS rank="<<rank<<" files="<<count<<std::endl;
 auto root=fs::path("results/qwen");
 for(uint32_t i=0;i<count;++i){
 auto meta=string();std::array<unsigned char,32> digest{};if(!read(reinterpret_cast<char*>(digest.data()),32)||!check("weight",meta+std::string(reinterpret_cast<char*>(digest.data()),32)))return 22;
 std::istringstream m(meta);std::string name,extra;uint64_t bytes;if(!(m>>name>>bytes)||(m>>extra)||!valid_weight_name(name)||!bytes||bytes>(1ULL<<34))return 22;
 auto verify=[&](const fs::path& path){
 BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;std::array<unsigned char,32> got{};
 if(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)<0)return false;
 bool ok=BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,0)>=0;
 std::ifstream file(path,std::ios::binary);std::array<char,65536> buf{};if(!file)ok=false;
 while(ok&&(file.read(buf.data(),buf.size())||file.gcount()))ok=BCryptHashData(hash,reinterpret_cast<PUCHAR>(buf.data()),ULONG(file.gcount()),0)>=0;
 if(ok)ok=file.eof()&&!file.bad()&&BCryptFinishHash(hash,got.data(),32,0)>=0;
 if(hash)BCryptDestroyHash(hash);BCryptCloseAlgorithmProvider(alg,0);return ok&&equal_mac(got,digest);
 };
 auto dest=root/name;char need=!(fs::is_regular_file(dest)&&!fs::is_symlink(dest)&&fs::file_size(dest)==bytes&&verify(dest));
 if(!transfer(fd,&need,1,true))return 22;
 if(need)cache_weight(root,name,bytes,read,verify);
 char ok=1;if(!transfer(fd,&ok,1,true))return 22;
 std::cout<<"WEIGHT_READY "<<(i+1)<<"/"<<count<<" "<<name<<" bytes="<<bytes<<" downloaded="<<int(need)<<std::endl;
 }
 if(!check("start",""))return 23;
 for(size_t i=0;i<ips.size();++i){auto variable="GPUCPU_NODE_"+std::to_string(i);if(_putenv_s(variable.c_str(),ips[i].c_str())!=0)return 23;}
 std::vector<char*> argv;for(auto& s:args)argv.push_back(s.data());
 std::cout<<"AUTO_MODEL_START"<<std::endl;return mixed_model_main(int(argv.size()),argv.data());
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 24;}
}
#endif
int authenticated_local(const char* host="127.0.0.1",bool report=false,bool task=false,bool model=false){
 char keybuf[65]{};DWORD n=GetEnvironmentVariableA("GPUCPU_TEST_KEY",keybuf,sizeof(keybuf));
 if(n!=64)return 13;
 std::string key(keybuf,n),a,b(32,'\0');SecureZeroMemory(keybuf,sizeof(keybuf));
 if(!random_nonce(a))return 14;
 WSADATA w{};if(WSAStartup(MAKEWORD(2,2),&w))return 14;
 SOCKET fd=INVALID_SOCKET;
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(28833);if(inet_pton(AF_INET,host,&addr.sin_addr)!=1){WSACleanup();return 16;}
 DWORD timeout=model?1200000:5000;int rc=15;const unsigned attempts=model?180:60;
 for(unsigned i=0;i<attempts;++i){
  fd=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);if(fd==INVALID_SOCKET)break;
  setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
  setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
  int no_delay=1;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,reinterpret_cast<const char*>(&no_delay),sizeof(no_delay));
  if(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0)break;
  auto err=WSAGetLastError();closesocket(fd);fd=INVALID_SOCKET;
  if(i+1==attempts)std::cerr<<"CONTROL_CONNECT_FAILED WSA="<<err<<" host="<<host<<std::endl;
  else Sleep(500);
 }
 if(fd!=INVALID_SOCKET){
 std::array<unsigned char,32> proof{},expected{},reply{};
 if(transfer(fd,a.data(),32,true)&&transfer(fd,b.data(),32,false)&&transfer(fd,reinterpret_cast<char*>(reply.data()),32,false)&&hmac(key,"GPUCPU/1 server "+a+b,expected)&&equal_mac(reply,expected)&&hmac(key,"GPUCPU/1 worker "+a+b,proof)&&transfer(fd,reinterpret_cast<char*>(proof.data()),32,true)){
 char ack=0;if(transfer(fd,&ack,1,false)&&ack==1){
 if(!report){std::cout<<"MUTUAL_AUTH_PASS\n";rc=0;}
 else {
 MEMORYSTATUSEX m{};m.dwLength=sizeof(m);SYSTEM_INFO si{};GetNativeSystemInfo(&si);
 if(GlobalMemoryStatusEx(&m)){
 std::string payload=std::to_string(si.dwNumberOfProcessors)+" "+std::to_string(m.ullTotalPhys)+" "+std::to_string(m.ullAvailPhys);
 std::array<unsigned char,32> tag{},receipt{},want{};
 unsigned char length=static_cast<unsigned char>(payload.size());
 if(payload.size()<=128&&hmac(key,"GPUCPU/1 inventory "+a+b+payload,tag)&&transfer(fd,reinterpret_cast<char*>(&length),1,true)&&transfer(fd,payload.data(),int(payload.size()),true)&&transfer(fd,reinterpret_cast<char*>(tag.data()),32,true)&&transfer(fd,reinterpret_cast<char*>(receipt.data()),32,false)&&hmac(key,"GPUCPU/1 receipt "+a+b+payload,want)&&equal_mac(receipt,want)){std::cout<<"INVENTORY_PASS\n";rc=0;
 #ifdef GPUCPU_EMBED_MIXED
 if(model){rc=receive_model(fd,key,a,b);if(rc)std::cerr<<"AUTO_MODEL_FAILED code="<<rc<<std::endl;}
 #endif
 if(task){
 rc=17;
 std::string request(12,'\0');std::array<unsigned char,32> mac{},expected{},result_mac{};
 if(transfer(fd,request.data(),12,false)&&transfer(fd,reinterpret_cast<char*>(mac.data()),32,false)&&hmac(key,"GPUCPU/1 task "+a+b+request,expected)&&equal_mac(mac,expected)&&request.substr(0,8)=="GEMM0064"){
 unsigned int seed=0;for(int i=8;i<12;++i)seed=(seed<<8)|static_cast<unsigned char>(request[i]);
 constexpr int n=64;std::vector<float>x(n*n),y(n*n),z(n*n,0);
 for(int i=0;i<n*n;++i){x[i]=float((seed+unsigned(i))%17);y[i]=float((seed+unsigned(i)*3u)%13);}
 std::vector<float> wt(n*n);
 for(int k=0;k<n;++k)for(int j=0;j<n;++j)wt[j*n+k]=y[k*n+j];
 cpu_native::strict_decode_fused({n,n,n},x.data(),wt.data(),z.data());
 std::string result;result.reserve(n*n*4);
 for(float v:z){auto u=static_cast<uint32_t>(v);for(int shift=24;shift>=0;shift-=8)result.push_back(static_cast<char>((u>>shift)&255));}
 if(hmac(key,"GPUCPU/1 result "+a+b+request+result,result_mac)&&transfer(fd,result.data(),int(result.size()),true)&&transfer(fd,reinterpret_cast<char*>(result_mac.data()),32,true)&&transfer(fd,reinterpret_cast<char*>(mac.data()),32,false)&&hmac(key,"GPUCPU/1 accepted "+a+b+request+result,expected)&&equal_mac(mac,expected)){std::cout<<"REMOTE_GEMM_PASS\n";rc=0;}
 }
 }}
 }
 }
 }
 }
 closesocket(fd);
 }
 SecureZeroMemory(key.data(),key.size());WSACleanup();return rc;
}
int challenge_test(){
 std::string a,b; if(!random_nonce(a)||!random_nonce(b)||a==b)return 10;
 const std::string key(32,'K');
 std::array<unsigned char,32> proof{},expected{},fresh{},server{},wrong{};
 if(!hmac(key,"GPUCPU/1 worker "+a+b,proof)||!hmac(key,"GPUCPU/1 worker "+a+b,expected)||!hmac(key,"GPUCPU/1 worker "+b+a,fresh)||!hmac(key,"GPUCPU/1 server "+a+b,server)||!hmac(std::string(32,'X'),"GPUCPU/1 worker "+a+b,wrong))return 11;
 if(!equal_mac(proof,expected)||equal_mac(proof,fresh)||equal_mac(proof,server)||equal_mac(proof,wrong))return 12;
 std::cout<<"CHALLENGE_SELF_TEST_PASS\n";return 0;
}
int auth_test(){
 std::array<unsigned char,32> mac{},changed{};
 const std::string key(20,char(0x0b));
 const std::string expected="b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7";
 if(!hmac(key,"Hi There",mac)||!hmac(key,"Hi There!",changed))return 8;
 const char* digits="0123456789abcdef";std::string hex;
 for(auto b:mac){hex+=digits[b>>4];hex+=digits[b&15];}
 if(hex!=expected||mac==changed)return 9;
 std::cout<<"HMAC_SELF_TEST_PASS\n";return 0;
}
int worker_main(int argc,char**argv){
 int cpu1[4]{},cpu7[4]{};__cpuid(cpu1,1);__cpuidex(cpu7,7,0);
 const bool sse42=(cpu1[2]&(1<<20))!=0;
 const bool os_avx=(cpu1[2]&(1<<27))&&(cpu1[2]&(1<<28))&&((_xgetbv(0)&6)==6);
 const bool avx2=os_avx&&(cpu7[1]&(1<<5));
 const bool fma3=os_avx&&(cpu1[2]&(1<<12));
 MEMORYSTATUSEX m{};m.dwLength=sizeof(m);if(!GlobalMemoryStatusEx(&m))return 1;
 SYSTEM_INFO s{};GetNativeSystemInfo(&s);
 if(s.wProcessorArchitecture!=PROCESSOR_ARCHITECTURE_AMD64)return 2;
 std::cout<<"GPUtoCPU Windows Worker W1\n"
 <<"logical_cpus="<<s.dwNumberOfProcessors<<"\n"
 <<"isa_sse42="<<sse42<<" isa_avx2="<<avx2<<" isa_fma3="<<fma3<<"\n"
 <<"physical_bytes="<<m.ullTotalPhys<<"\n"
 <<"available_bytes="<<m.ullAvailPhys<<"\n"
 <<"suggested_budget_bytes="<<(m.ullAvailPhys/4*3)<<"\n";
 #ifdef GPUCPU_EMBED_MIXED
 if(argc==2&&std::string(argv[1])=="--auto-join-model"){std::string peer;int rc=discover(false,&peer);return rc?rc:authenticated_local(peer.c_str(),true,false,true);}
 if(argc==3&&std::string(argv[1])=="--auto-model")return authenticated_local(argv[2],true,false,true);
 #endif
 if(argc==3&&std::string(argv[1])=="--task-test")return authenticated_local(argv[2],true,true);
 if(argc==3&&std::string(argv[1])=="--inventory-test")return authenticated_local(argv[2],true);
 if(argc==3&&std::string(argv[1])=="--peer-test")return authenticated_local(argv[2]);
 if(argc==2&&std::string(argv[1])=="--mutual-test")return authenticated_local();
 if(argc==2&&std::string(argv[1])=="--challenge-test")return challenge_test();
 if(argc==2&&std::string(argv[1])=="--auth-test")return auth_test();
 if(argc==2&&std::string(argv[1])=="--discover-test")return discover(true);
 if(argc==2&&std::string(argv[1])=="--discover")return discover(false);
 if(argc==2&&std::string(argv[1])=="--register-test")return register_local("GPUCPU/1 "+std::to_string(s.dwNumberOfProcessors)+" "+std::to_string(m.ullTotalPhys)+" "+std::to_string(m.ullAvailPhys)+"\n");
 if(argc==2&&std::string(argv[1])=="--self-test"){
 constexpr int n=64;std::vector<float>a(n*n,1),b(n*n,2),c(n*n,0);
 cpu_native::strict_decode_fused({n,n,n},a.data(),b.data(),c.data());
 for(float x:c)if(x!=128)return 3;
 std::cout<<"SELF_TEST_PASS\n";return 0;
 }
 if(argc==1||(argc==2&&std::string(argv[1])=="--join-once")){
 bool once=argc==2;char key[65]{};if(GetEnvironmentVariableA("GPUCPU_TEST_KEY",key,sizeof(key))!=64){std::cout<<"Enter cluster enrollment key (64 characters): "<<std::flush;std::string input;std::getline(std::cin,input);if(input.size()!=64)return 13;SetEnvironmentVariableA("GPUCPU_TEST_KEY",input.c_str());SecureZeroMemory(input.data(),input.size());}SecureZeroMemory(key,sizeof(key));
 do{std::string peer;int rc=discover(once,&peer);if(!rc){
#ifdef GPUCPU_EMBED_MIXED
 if(!once)rc=authenticated_local(peer.c_str(),true,false,true);else
#endif
 rc=authenticated_local(peer.c_str(),true,true);
 }if(!rc)std::cout<<"AUTO_JOIN_TASK_PASS\n";else std::cout<<"Join failed; retrying when enabled. code="<<rc<<"\n";if(once)return rc;Sleep(3000);}while(true);
 }
 return 2;
}

#ifdef GPUCPU_EMBED_MIXED
int mixed_model_main(int argc,char** argv);
#endif
#ifdef GPUCPU_EMBED_V98
int v98_worker_main(int,char**);
#endif
int main(int argc,char** argv){
#ifdef GPUCPU_EMBED_V98
 if(argc>=2&&std::string(argv[1])=="--v98-model")return v98_worker_main(argc-1,argv+1);
#endif
#ifdef GPUCPU_EMBED_MIXED
 if(argc>=2&&std::string(argv[1])=="--model"){
 try{return mixed_model_main(argc-1,argv+1);}
 catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 20;}
 }
#endif
 return worker_main(argc,argv);
}
