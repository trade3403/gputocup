#include "../engine/native/layout_strategies.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
using namespace cpu_native;
int main(){
    std::mt19937 rng(123);
    for(std::size_t nodes:{10u,48u,128u}){
        std::size_t improved=0,equal=0,at_bound_v2=0,at_bound_v3=0,admit_v2=0,admit_v3=0;
        std::size_t sum_v2=0,sum_v3=0,sum_live=0;double old_time=0,new_time=0;
        for(int t=0;t<200;++t){
            std::vector<TensorNode> g;
            for(std::size_t i=0;i<nodes;++i){
                TensorNode n{64*(1+rng()%4096),{},rng()%30==0};
                if(i){n.inputs.push_back(rng()%i);if(rng()%3==0)n.inputs.push_back(rng()%i);}
                g.push_back(n);
            }
            constexpr std::size_t budget=128*1024*1024;
            auto start=std::chrono::steady_clock::now();auto a=plan_arena(g,budget);
            old_time+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            start=std::chrono::steady_clock::now();auto b=choose_layout(g,budget);
            new_time+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if(b.plan.arena_bytes>a.arena_bytes||b.plan.peak_live_bytes!=a.peak_live_bytes)return 1;
            improved+=b.plan.arena_bytes<a.arena_bytes;equal+=b.plan.arena_bytes==a.arena_bytes;
            at_bound_v2+=a.arena_bytes==a.peak_live_bytes;at_bound_v3+=b.plan.arena_bytes==a.peak_live_bytes;
            sum_v2+=a.arena_bytes;sum_v3+=b.plan.arena_bytes;sum_live+=a.peak_live_bytes;
            auto tight=a.peak_live_bytes+a.peak_live_bytes/20;
            try{plan_arena(g,tight);++admit_v2;}catch(const std::bad_alloc&){}
            try{choose_layout(g,tight);++admit_v3;}catch(const std::bad_alloc&){}
        }
        std::cout<<std::setprecision(12)<<"{\"nodes\":"<<nodes<<",\"graphs\":200,\"improved\":"<<improved
          <<",\"equal\":"<<equal<<",\"at_bound_v2\":"<<at_bound_v2<<",\"at_bound_v3\":"<<at_bound_v3
          <<",\"admitted_v2\":"<<admit_v2<<",\"admitted_v3\":"<<admit_v3
          <<",\"sum_v2_bytes\":"<<sum_v2<<",\"sum_v3_bytes\":"<<sum_v3<<",\"sum_live_bytes\":"<<sum_live
          <<",\"planning_v2_seconds\":"<<old_time<<",\"planning_v3_seconds\":"<<new_time<<"}"<<std::endl;
    }
}
