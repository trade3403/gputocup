#include "../engine/native/tensor_pool.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <thread>
#include <atomic>
#include <limits>
using cpu_native::TensorPool;
int main(){
    {
        TensorPool p(4096);
        auto a=p.acquire(65);assert(a.size()==65&&a.capacity()==128);
        assert(reinterpret_cast<std::uintptr_t>(a.data())%64==0);
        auto b=p.acquire(65);assert(a.data()!=b.data());
        std::memset(a.data(),0x21,a.size());std::memset(b.data(),0x42,b.size());
        auto ptr=a.data();a.reset();
        auto c=p.acquire(65);assert(c.data()==ptr&&p.stats().reuses==1);
        for(std::size_t i=0;i<b.size();++i)assert(b.data()[i]==0x42);
        auto d=std::move(c);assert(!c&&d.data()==ptr);
        b=std::move(d);assert(!d&&b.data()==ptr);
        b.reset();p.trim();assert(p.stats().owned==0&&p.stats().live==0);
    }
    {
        TensorPool p(1024);
        auto a=p.acquire(768);
        bool rejected=false;try{auto b=p.acquire(320);(void)b;}catch(const std::bad_alloc&){rejected=true;}
        assert(rejected&&p.stats().live==768);
        a.reset();
        auto b=p.acquire(512);
        assert(p.stats().owned<=1024&&p.stats().evictions==1);
        assert(p.stats().peak_owned<=1024);
    }
    {
        TensorPool p(512,0);
        auto a=p.acquire(512);a.reset();assert(p.stats().owned==0);
        bool rejected=false;try{auto b=p.acquire(std::numeric_limits<std::size_t>::max());(void)b;}catch(const std::bad_alloc&){rejected=true;}
        assert(rejected);
        rejected=false;try{auto b=p.acquire(0);(void)b;}catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    }
    {
        TensorPool::Lease a;
        {TensorPool p(1024);a=p.acquire(128);std::memset(a.data(),7,a.size());}
        assert(a.data()[127]==7);a.reset();
    }
    {
        TensorPool p(8*1024*1024,8);
        std::atomic<bool> ok{true};
        auto worker=[&](unsigned char value){
            for(int i=0;i<100;i++){
                auto a=p.acquire(1024*1024);std::memset(a.data(),value,a.size());
                if(!std::all_of(a.data(),a.data()+a.size(),[&](unsigned char c){return c==value;}))ok=false;
            }
        };
        std::thread a(worker,1),b(worker,2),c(worker,3),d(worker,4);
        a.join();b.join();c.join();d.join();
        assert(ok&&p.stats().live==0&&p.stats().peak_owned<=8*1024*1024);
    }
}
