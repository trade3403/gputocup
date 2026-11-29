// Synthetic FP32 sequential DAG, not actual model graph or inference.
#include "../engine/native/layout_strategies.hpp"
#include "../engine/native/tensor_pool.hpp"
#include <array>
#include <new>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>
using namespace cpu_native;
using Clock=std::chrono::steady_clock;
constexpr std::size_t MiB=1024*1024;
std::vector<TensorNode> graph_for(const std::string& work){
    if(work=="chain")return {{64*MiB,{}},{32*MiB,{0}},{16*MiB,{1}},{64*MiB,{2}},{32*MiB,{3}},{8*MiB,{4},true}};
    if(work=="skip")return {{32*MiB,{}},{64*MiB,{0}},{16*MiB,{1}},{32*MiB,{2}},{64*MiB,{3,0}},{8*MiB,{4},true}};
    if(work=="mixed")return {{103*MiB,{}},{16*MiB,{0}},{8*MiB,{1}},{64*MiB,{2}},{48*MiB,{3}},{16*MiB,{4},true}};
    throw std::invalid_argument("work");
}
int main(int argc,char** argv){
    try{
        if(argc!=4)throw std::invalid_argument("mode workload trial");
        std::string mode=argv[1],work=argv[2];int trial=std::stoi(argv[3]);
        if(mode!="v2"&&mode!="v3")throw std::invalid_argument("mode");
        auto graph=graph_for(work);
        constexpr std::size_t budget=256*MiB;
        auto t=Clock::now();
        LayoutChoice choice;
        if(mode=="v2"){choice.plan=plan_arena(graph,budget);choice.strategy="v2_best_fit";}
        else choice=choose_layout(graph,budget);
        auto plan=choice.plan;
        double planning=std::chrono::duration<double>(Clock::now()-t).count();
        TensorPool pool(budget,0);
        TensorPool::Lease slab;
        t=Clock::now();
        slab=pool.acquire(plan.arena_bytes);
        double setup=std::chrono::duration<double>(Clock::now()-t).count();
        std::vector<std::array<float,256>> expected(graph.size());
        for(std::size_t i=0;i<graph.size();++i)
            for(std::size_t k=0;k<256;++k){
                float x=static_cast<float>((k+i)%17);
                for(auto parent:graph[i].inputs)x+=expected[parent][k];
                expected[i][k]=x;
            }
        std::size_t verified=0;double wall=0,compute=0;
        for(int iter=0;iter<8;++iter){
            auto begin=Clock::now();
            std::vector<TensorPool::Lease> leases(graph.size());
            std::vector<float*> ptr(graph.size(),nullptr);
            for(std::size_t i=0;i<graph.size();++i){
                auto n=graph[i].bytes/sizeof(float);
                ptr[i]=reinterpret_cast<float*>(slab.data()+plan.tensors[i].offset);
                auto* dst=ptr[i];
                auto start=Clock::now();
                for(std::size_t k=0;k<n;++k){
                    float x=static_cast<float>(((k%256)+i)%17);
                    for(auto parent:graph[i].inputs)x+=ptr[parent][k%(graph[parent].bytes/sizeof(float))];
                    // Explicit placement construction establishes float lifetime in C++17 raw storage.
                    ::new(static_cast<void*>(dst+k)) float(x);
                }
                compute+=std::chrono::duration<double>(Clock::now()-start).count();
                for(std::size_t k=0;k<n;++k)if(dst[k]!=expected[i][k%256])throw std::runtime_error("FP32 mismatch");
                verified+=n;
                for(std::size_t j=0;j<=i;++j)if(plan.tensors[j].last==i){leases[j].reset();ptr[j]=nullptr;}
            }
            wall+=std::chrono::duration<double>(Clock::now()-begin).count();
        }
        auto stats=pool.stats();
        rusage u{};if(getrusage(RUSAGE_SELF,&u))throw std::runtime_error("rusage");
        slab.reset();pool.trim();if(pool.stats().owned)throw std::runtime_error("trim");
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"workload\":\""<<work<<"\",\"trial\":"<<trial
          <<",\"strategy\":\""<<choice.strategy<<"\",\"search_attempts\":"<<choice.attempts<<",\"budget_bytes\":"<<budget<<",\"peak_live_bound_bytes\":"<<plan.peak_live_bytes
          <<",\"planned_arena_bytes\":"<<plan.arena_bytes<<",\"peak_owned_bytes\":"<<stats.peak_owned
          <<",\"allocations\":"<<stats.allocations<<",\"reuses\":"<<stats.reuses<<",\"verified_fp32_elements\":"<<verified
          <<",\"planning_seconds\":"<<planning<<",\"setup_seconds\":"<<setup<<",\"compute_seconds\":"<<compute
          <<",\"wall_seconds\":"<<wall<<",\"peak_rss_kib\":"<<u.ru_maxrss<<",\"all_exact\":true}"<<std::endl;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
