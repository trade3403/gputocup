#include "../engine/native/layout_strategies.hpp"
#include <cassert>
#include <random>
using namespace cpu_native;
int main(){
    const std::vector<TensorNode> chain={{64*64,{}},{32*64,{0}},{16*64,{1}},
        {64*64,{2}},{32*64,{3}},{8*64,{4},true}};
    auto old=plan_arena(chain,256*64);
    assert(old.arena_bytes==112*64);
    auto p=choose_layout(chain,96*64);
    assert(p.plan.arena_bytes==96*64);
    assert(p.plan.peak_live_bytes==96*64);
    bool rejected=false;try{choose_layout(chain,96*64-1);}catch(const std::bad_alloc&){rejected=true;}
    assert(rejected);
    rejected=false;try{choose_layout({{64,{0}}},1024);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    std::mt19937 rng(42);
    for(int t=0;t<400;++t){
        std::vector<TensorNode> g;
        const std::size_t count=t%2?10:48;
        for(std::size_t i=0;i<count;++i){
            TensorNode n{1+rng()%8192,{},rng()%20==0};
            if(i){n.inputs.push_back(rng()%i);if(rng()%3==0)n.inputs.push_back(rng()%i);}
            g.push_back(n);
        }
        auto a=plan_arena(g,1024*1024);auto b=choose_layout(g,1024*1024);
        assert(b.plan.arena_bytes<=a.arena_bytes&&a.peak_live_bytes==b.plan.peak_live_bytes);
        assert(b.attempts<=10000);
        for(std::size_t i=0;i<count;++i)assert(a.tensors[i].last==b.plan.tensors[i].last);
        audit_layout(b.plan,1024*1024);
        auto c=choose_layout(g,a.arena_bytes);
        assert(c.plan.arena_bytes<=a.arena_bytes);
    }
}
