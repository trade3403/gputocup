#pragma once
// Sequential static DAG planner. Each node produces one distinct tensor.
// Inclusive lifetime: inputs remain live through the entire consuming operation.
// No views, in-place operations, asynchronous readers, external weights or dynamic shapes.
#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
namespace cpu_native {
struct TensorNode {
    std::size_t bytes;
    std::vector<std::size_t> inputs;
    bool retain=false;
};
struct TensorPlacement {
    std::size_t offset=0,capacity=0,last=0;
};
struct ArenaPlan {
    std::vector<TensorPlacement> tensors;
    std::size_t arena_bytes=0,peak_live_bytes=0;
};
inline std::size_t aligned_tensor(std::size_t n){
    if(!n||n>std::numeric_limits<std::size_t>::max()-63)
        throw std::invalid_argument("invalid tensor size");
    return (n+63)&~std::size_t(63);
}
inline ArenaPlan plan_arena(const std::vector<TensorNode>& graph,std::size_t budget){
    if(graph.empty()||graph.size()>4096||budget<64)throw std::invalid_argument("graph limits");
    ArenaPlan result;result.tensors.resize(graph.size());
    std::vector<std::vector<std::size_t>> expire(graph.size());
    for(std::size_t i=0;i<graph.size();++i){
        auto& p=result.tensors[i];p.capacity=aligned_tensor(graph[i].bytes);
        p.last=graph[i].retain?graph.size()-1:i;
        for(auto input:graph[i].inputs){
            if(input>=i)throw std::invalid_argument("graph must be topological");
            result.tensors[input].last=std::max(result.tensors[input].last,i);
        }
    }
    for(std::size_t i=0;i<graph.size();++i)expire[result.tensors[i].last].push_back(i);
    std::map<std::size_t,std::size_t> free; // offset -> length, disjoint and coalesced
    auto release=[&](std::size_t offset,std::size_t size){
        auto next=free.lower_bound(offset);
        if(next!=free.begin()){
            auto prev=std::prev(next);
            if(prev->first+prev->second==offset){
                offset=prev->first;size+=prev->second;free.erase(prev);
            }
        }
        if(next!=free.end()&&offset+size==next->first){
            size+=next->second;free.erase(next);
        }
        free.emplace(offset,size);
    };
    std::size_t live=0;
    for(std::size_t i=0;i<graph.size();++i){
        auto& p=result.tensors[i];
        if(p.capacity>budget-live)throw std::bad_alloc();
        auto best=free.end();
        for(auto it=free.begin();it!=free.end();++it)
            if(it->second>=p.capacity&&(best==free.end()||it->second<best->second))best=it;
        if(best!=free.end()){
            p.offset=best->first;auto remaining=best->second-p.capacity;free.erase(best);
            if(remaining)free.emplace(p.offset+p.capacity,remaining);
        }else{
            // Extend an idle tail instead of leaving an unusable fragment at the end.
            std::size_t tail=0;
            if(!free.empty()){
                auto end=std::prev(free.end());
                if(end->first+end->second==result.arena_bytes){tail=end->second;}
            }
            const auto grow=p.capacity-tail;
            if(grow>budget-result.arena_bytes)throw std::bad_alloc();
            if(tail)free.erase(std::prev(free.end()));
            p.offset=result.arena_bytes-tail;result.arena_bytes+=grow;
        }
        live+=p.capacity;result.peak_live_bytes=std::max(result.peak_live_bytes,live);
        for(auto j:expire[i]){
            const auto& q=result.tensors[j];release(q.offset,q.capacity);live-=q.capacity;
        }
    }
    // Independent overlap and bounds audit; O(N^2), capped at 4096 nodes.
    for(std::size_t i=0;i<graph.size();++i){
        const auto& a=result.tensors[i];
        if(a.offset%64||a.offset>result.arena_bytes||a.capacity>result.arena_bytes-a.offset)
            throw std::logic_error("arena bounds");
        for(std::size_t j=i+1;j<=a.last;++j){
            const auto& b=result.tensors[j];
            if(a.offset<b.offset+b.capacity&&b.offset<a.offset+a.capacity)
                throw std::logic_error("live tensor overlap");
        }
    }
    return result;
}
}
