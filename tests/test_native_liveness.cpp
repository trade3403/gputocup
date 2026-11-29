#include "../engine/native/liveness_arena.hpp"
#include <cassert>
#include <random>
using namespace cpu_native;
int main(){
    {
        std::vector<TensorNode> g={{64,{}},{128,{0}},{64,{1}},{64,{2},true}};
        auto p=plan_arena(g,192);
        assert(p.arena_bytes==192&&p.peak_live_bytes==192);
        assert(p.tensors[0].offset==p.tensors[2].offset);
        assert(p.tensors[0].last==1&&p.tensors[1].last==2);
        bool rejected=false;try{plan_arena(g,191);}catch(const std::bad_alloc&){rejected=true;}
        assert(rejected);
    }
    {
        std::vector<TensorNode> g={{64,{},true},{64,{0}},{64,{1}},{64,{2}}};
        auto p=plan_arena(g,192);
        assert(p.tensors[0].last==3);
        for(std::size_t i=1;i<4;++i)assert(p.tensors[i].offset!=p.tensors[0].offset);
    }
    {
        bool rejected=false;try{plan_arena({{64,{0}}},1024);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
        rejected=false;try{plan_arena({{0,{}}},1024);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
        rejected=false;try{plan_arena({{std::numeric_limits<std::size_t>::max(),{}}},1024);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    }
    // Compare against independent live-byte enumeration on randomized small DAGs.
    std::mt19937 rng(42);
    for(int t=0;t<200;++t){
        std::vector<TensorNode> g;
        for(std::size_t i=0;i<40;++i){
            TensorNode n{1+rng()%2048,{},rng()%20==0};
            if(i){n.inputs.push_back(rng()%i);if(rng()%3==0)n.inputs.push_back(rng()%i);}
            g.push_back(n);
        }
        auto p=plan_arena(g,1024*1024);
        std::size_t peak=0;
        for(std::size_t step=0;step<g.size();++step){
            std::size_t live=0;
            for(std::size_t j=0;j<=step;++j){
                bool active=g[j].retain||j==step;
                for(std::size_t k=step;k<g.size()&&!active;++k)
                    active=std::find(g[k].inputs.begin(),g[k].inputs.end(),j)!=g[k].inputs.end();
                if(active)live+=aligned_tensor(g[j].bytes);
            }
            peak=std::max(peak,live);
        }
        assert(peak==p.peak_live_bytes&&p.arena_bytes>=peak);
    }
}
