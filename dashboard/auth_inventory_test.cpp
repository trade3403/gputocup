#include "auth_inventory.hpp"
#include <thread>
#include <unistd.h>
using namespace dashboard;
bool trial(bool tamper){
 int f[2];if(socketpair(AF_UNIX,SOCK_STREAM,0,f))return false;
 Registry r;std::string key(64,'K');bool accepted=false;
 std::thread server([&]{accepted=inventory_session(f[0],key,"test-node","windows",r);close(f[0]);});
 std::string a(32,'A'),b(32,'\0'),payload="8 16000 8000";Mac p{},q{};
 unsigned char ack=0,len=static_cast<unsigned char>(payload.size());
 bool ok=io_exact(f[1],a.data(),32,true)&&io_exact(f[1],b.data(),32,false)&&io_exact(f[1],q.data(),32,false)&&mac(key,"GPUCPU/1 server "+a+b,p)&&p==q&&mac(key,"GPUCPU/1 worker "+a+b,p)&&io_exact(f[1],p.data(),32,true)&&io_exact(f[1],&ack,1,false)&&ack==1&&mac(key,"GPUCPU/1 inventory "+a+b+payload,p);
 if(tamper)p[0]^=1;
 ok=ok&&io_exact(f[1],&len,1,true)&&io_exact(f[1],payload.data(),payload.size(),true)&&io_exact(f[1],p.data(),32,true);
 if(!tamper)ok=ok&&io_exact(f[1],q.data(),32,false)&&mac(key,"GPUCPU/1 receipt "+a+b+payload,p)&&p==q;
 close(f[1]);server.join();auto t=r.totals(Clock::now());
 return ok&&(tamper?(!accepted&&t.nodes==0):(accepted&&t.nodes==1&&t.threads==8&&t.total==16000));
}
int main(){return trial(false)&&trial(true)?0:1;}
