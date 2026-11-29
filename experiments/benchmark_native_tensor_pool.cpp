// Matched allocation and full-buffer workload. Synthetic, not model inference.
#include "../engine/native/tensor_pool.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>
using cpu_native::TensorPool;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv){
    try{
        if(argc!=4)throw std::runtime_error("mode workload trial");
        const std::string mode=argv[1],work=argv[2];
        const int trial=std::stoi(argv[3]);
        if(mode!="fresh"&&mode!="pool")throw std::runtime_error("mode");
        if(work!="fixed"&&work!="mixed"&&work!="pressure")throw std::runtime_error("workload");
        constexpr std::size_t MiB=1024*1024;
        const std::size_t budget=work=="pressure"?160*MiB:256*MiB;
        TensorPool pool(budget,mode=="pool"?32:0);
        double alloc=0,release=0,wall=0,fill=0;
        std::size_t bytes=0,requests=0;
        for(int step=0;step<24;++step){
            const auto start=Clock::now();
            std::array<std::size_t,3> sizes{};
            if(work=="fixed")sizes={108115920,32*MiB,8*MiB};
            else if(work=="mixed")sizes={step%2?108115920u:64*MiB,step%3?16*MiB:32*MiB,4*MiB};
            else sizes=step%2?std::array<std::size_t,3>{108115920,16*MiB,8*MiB}:std::array<std::size_t,3>{64*MiB,48*MiB,16*MiB};
            std::array<TensorPool::Lease,3> leases;
            auto t=Clock::now();
            for(std::size_t i=0;i<3;++i)leases[i]=pool.acquire(sizes[i]);
            alloc+=std::chrono::duration<double>(Clock::now()-t).count();
            t=Clock::now();
            for(std::size_t i=0;i<3;++i)std::memset(leases[i].data(),static_cast<unsigned char>(step*3+i),sizes[i]);
            fill+=std::chrono::duration<double>(Clock::now()-t).count();
            for(std::size_t i=0;i<3;++i){
                auto& a=leases[i];auto expected=static_cast<unsigned char>(step*3+i);
                if(!std::all_of(a.data(),a.data()+a.size(),[&](unsigned char c){return c==expected;}))
                    throw std::runtime_error("data mismatch");
                bytes+=sizes[i];++requests;
            }
            t=Clock::now();for(auto& a:leases)a.reset();
            release+=std::chrono::duration<double>(Clock::now()-t).count();
            wall+=std::chrono::duration<double>(Clock::now()-start).count();
        }
        auto s=pool.stats();if(s.live||s.peak_owned>budget)throw std::runtime_error("budget violation");
        rusage usage{};if(getrusage(RUSAGE_SELF,&usage))throw std::runtime_error("rusage");
        auto retained=s.owned;pool.trim();
        if(pool.stats().owned)throw std::runtime_error("trim");
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"workload\":\""<<work<<"\",\"trial\":"<<trial
          <<",\"requests\":"<<requests<<",\"verified_bytes\":"<<bytes<<",\"budget_bytes\":"<<budget
          <<",\"allocations\":"<<s.allocations<<",\"reuses\":"<<s.reuses<<",\"evictions\":"<<s.evictions
          <<",\"peak_live_bytes\":"<<s.peak_live<<",\"peak_owned_bytes\":"<<s.peak_owned<<",\"retained_before_trim_bytes\":"<<retained
          <<",\"allocation_seconds\":"<<alloc<<",\"release_seconds\":"<<release<<",\"fill_seconds\":"<<fill
          <<",\"wall_seconds\":"<<wall<<",\"peak_rss_kib\":"<<usage.ru_maxrss<<",\"all_exact\":true}"<<std::endl;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
