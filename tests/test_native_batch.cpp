#include "../engine/native/batched_channel.hpp"
#include <cassert>
#include <thread>
#include <vector>
using namespace cpu_native;
struct Pair {
    int listener=-1,a=-1,b=-1;
    Pair(){
        listener=socket(AF_INET,SOCK_STREAM,0);assert(listener>=0);
        sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        assert(bind(listener,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);
        assert(listen(listener,1)==0);socklen_t len=sizeof(addr);
        assert(getsockname(listener,reinterpret_cast<sockaddr*>(&addr),&len)==0);
        a=socket(AF_INET,SOCK_STREAM,0);assert(a>=0);
        assert(connect(a,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);
        b=accept(listener,nullptr,nullptr);assert(b>=0);
    }
    ~Pair(){close(a);close(b);close(listener);}
};
void test_transfer(bool first){
    Pair p;int size=4096;
    assert(setsockopt(p.a,SOL_SOCKET,SO_SNDBUF,&size,sizeof(size))==0);
    BatchedChannel a(p.a,first),b(p.b,!first);
    std::vector<unsigned char> data(1024*1024),out(data.size());
    for(std::size_t i=0;i<data.size();++i)data[i]=static_cast<unsigned char>(i*13);
    std::thread t([&]{b.receive_frame(out.data(),out.size());b.send_frame(out.data(),out.size());});
    a.send_frame(data.data(),data.size());
    std::vector<unsigned char> reply(data.size());
    a.receive_frame(reply.data(),reply.size());t.join();
    assert(data==reply&&data==out);
    assert(a.counters().writes>1);
    assert(a.counters().received_bytes==data.size()+Header{}.size());
}
int main(){
    for(bool first:{false,true}){
        test_transfer(first);
        {
            Pair p;BatchedChannel a(p.a,first);
            auto h=header(0,1);
            write_exact(p.b,h.data(),2,Clock::now()+std::chrono::seconds(1));
            unsigned char out=0;bool rejected=false;
            try{a.receive_frame(&out,1,std::chrono::milliseconds(50));}catch(const std::runtime_error&){rejected=true;}
            assert(rejected&&a.failed());
        }
        {
            Pair p;BatchedChannel a(p.a,first);
            unsigned char buf=0;bool rejected=false;
            auto start=Clock::now();
            try{a.receive_frame(&buf,1,std::chrono::milliseconds(40));}catch(const std::runtime_error&){rejected=true;}
            assert(rejected&&a.failed());
            assert(Clock::now()-start<std::chrono::seconds(2));
            rejected=false;try{a.receive_frame(&buf,1);}catch(const std::runtime_error&){rejected=true;}
            assert(rejected);
        }
        {
            Pair p;BatchedChannel a(p.a,first);
            auto h=header(1,1);
            write_exact(p.b,h.data(),h.size(),Clock::now()+std::chrono::seconds(1));
            unsigned char buf=0;bool rejected=false;
            try{a.receive_frame(&buf,1);}catch(const std::runtime_error&){rejected=true;}
            assert(rejected&&a.failed());
        }
        {
            Pair p;BatchedChannel a(p.a,first);
            auto h=header(0,4);write_exact(p.b,h.data(),h.size(),Clock::now()+std::chrono::seconds(1));
            unsigned char x=42;write_exact(p.b,&x,1,Clock::now()+std::chrono::seconds(1));
            shutdown(p.b,SHUT_WR);
            unsigned char buf[4]{};bool rejected=false;
            try{a.receive_frame(buf,4);}catch(const std::runtime_error&){rejected=true;}
            assert(rejected&&a.failed());
        }
    }
}
