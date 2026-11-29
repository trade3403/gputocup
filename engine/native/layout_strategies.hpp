#pragma once
// Static sequential graph layouts, no aliasing or execution reordering.
#include "liveness_arena.hpp"
#include <numeric>
#include <string>
namespace cpu_native {
struct LayoutChoice {
    ArenaPlan plan;
    std::string strategy;
    std::size_t attempts=0;
};
inline ArenaPlan lifetime_info(const std::vector<TensorNode>& graph){
    if(graph.empty()||graph.size()>4096)throw std::invalid_argument("graph limits");
    ArenaPlan p;p.tensors.resize(graph.size());
    for(std::size_t i=0;i<graph.size();++i){
        p.tensors[i].capacity=aligned_tensor(graph[i].bytes);
        p.tensors[i].last=graph[i].retain?graph.size()-1:i;
        for(auto j:graph[i].inputs){
            if(j>=i)throw std::invalid_argument("graph must be topological");
            p.tensors[j].last=std::max(p.tensors[j].last,i);
        }
    }
    std::vector<std::size_t> end(graph.size(),0);
    std::size_t live=0;
    for(std::size_t i=0;i<graph.size();++i){
        auto n=p.tensors[i].capacity;
        if(n>std::numeric_limits<std::size_t>::max()-live)throw std::bad_alloc();
        live+=n;p.peak_live_bytes=std::max(p.peak_live_bytes,live);
        end[p.tensors[i].last]+=n;live-=end[i];
    }
    return p;
}
inline bool overlaps_time(const ArenaPlan& p,std::size_t i,std::size_t j){
    return i<=p.tensors[j].last&&j<=p.tensors[i].last;
}
inline void audit_layout(const ArenaPlan& p,std::size_t budget){
    if(p.arena_bytes>budget||p.arena_bytes<p.peak_live_bytes)throw std::logic_error("arena capacity");
    for(std::size_t i=0;i<p.tensors.size();++i){
        const auto a=p.tensors[i];
        if(a.offset%64||a.offset>p.arena_bytes||a.capacity>p.arena_bytes-a.offset)
            throw std::logic_error("arena bounds");
        for(std::size_t j=i+1;j<=a.last;++j){
            const auto b=p.tensors[j];
            if(a.offset<b.offset+b.capacity&&b.offset<a.offset+a.capacity)
                throw std::logic_error("live overlap");
        }
    }
}
inline ArenaPlan offline_layout(ArenaPlan p,const std::vector<std::size_t>& order,std::size_t budget){
    std::vector<std::size_t> placed;
    for(auto i:order){
        auto& a=p.tensors[i];
        std::vector<std::pair<std::size_t,std::size_t>> occupied;
        for(auto j:placed)if(overlaps_time(p,i,j)){
            auto b=p.tensors[j];occupied.emplace_back(b.offset,b.offset+b.capacity);
        }
        std::sort(occupied.begin(),occupied.end());
        std::size_t pos=0;
        for(auto [lo,hi]:occupied){
            if(lo>=pos&&lo-pos>=a.capacity)break;
            pos=std::max(pos,hi);
        }
        if(pos>budget||a.capacity>budget-pos)throw std::bad_alloc();
        a.offset=pos;p.arena_bytes=std::max(p.arena_bytes,pos+a.capacity);
        placed.push_back(i);
    }
    return p;
}
// Bounded deterministic search for small graphs at the exact live-byte lower bound.
// Candidate boundaries are a heuristic; a failed search does not prove infeasibility.
inline bool bounded_pack(ArenaPlan& p,const std::vector<std::size_t>& order,
    std::size_t depth,std::size_t cap,std::size_t& attempts){
    if(depth==order.size())return true;
    auto i=order[depth];auto& a=p.tensors[i];
    if(a.capacity>cap)return false;
    std::vector<std::size_t> candidates{0,cap-a.capacity};
    for(std::size_t k=0;k<depth;++k){
        auto b=p.tensors[order[k]];
        if(b.offset+b.capacity<=cap-a.capacity)candidates.push_back(b.offset+b.capacity);
        if(b.offset>=a.capacity)candidates.push_back(b.offset-a.capacity);
    }
    std::sort(candidates.begin(),candidates.end());
    candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());
    for(auto pos:candidates){
        if(attempts>=10000)return false;
        ++attempts;
        bool ok=true;
        for(std::size_t k=0;k<depth&&ok;++k){
            auto j=order[k];auto b=p.tensors[j];
            if(overlaps_time(p,i,j)&&pos<b.offset+b.capacity&&b.offset<pos+a.capacity)ok=false;
        }
        if(ok){a.offset=pos;if(bounded_pack(p,order,depth+1,cap,attempts))return true;}
    }
    return false;
}
inline LayoutChoice choose_layout(const std::vector<TensorNode>& graph,std::size_t budget){
    if(budget<64)throw std::invalid_argument("budget");
    auto info=lifetime_info(graph);
    if(info.peak_live_bytes>budget)throw std::bad_alloc();
    LayoutChoice best;
    auto accept=[&](ArenaPlan p,const char* name){
        audit_layout(p,budget);
        if(best.strategy.empty()||p.arena_bytes<best.plan.arena_bytes){
            best.plan=std::move(p);best.strategy=name;
        }
    };
    try{accept(plan_arena(graph,budget),"v2_best_fit");}catch(const std::bad_alloc&){}
    std::vector<std::size_t> order(graph.size());std::iota(order.begin(),order.end(),0);
    auto try_order=[&](const char* name){
        if(!best.strategy.empty()&&best.plan.arena_bytes==info.peak_live_bytes)return;
        try{accept(offline_layout(info,order,budget),name);}catch(const std::bad_alloc&){}
    };
    std::reverse(order.begin(),order.end());try_order("reverse_time");
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){
        return info.tensors[a].capacity>info.tensors[b].capacity;
    });
    try_order("size_desc");
    auto size_order=order;
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){
        return info.tensors[a].last-a>info.tensors[b].last-b;
    });
    try_order("lifetime_desc");
    if(graph.size()<=12&&(best.strategy.empty()||best.plan.arena_bytes>info.peak_live_bytes)){
        auto p=info;auto cap=info.peak_live_bytes;
        if(bounded_pack(p,size_order,0,cap,best.attempts)){
            p.arena_bytes=cap;accept(std::move(p),"bounded_lower_bound");
        }
    }
    if(best.strategy.empty())throw std::bad_alloc();
    return best;
}
}
