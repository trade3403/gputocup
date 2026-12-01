#pragma once
#include <vector>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <string>
#include <set>
namespace cpu_native {
struct WorkloadPlan{
    std::string name;
    size_t nodes,requests;
    double seconds;
    bool feasible;
};
// Measurements must use the same workload and timing boundary. Prefer the
// fastest feasible plan, then fewer nodes within the configured noise margin.
inline WorkloadPlan select_workload(const std::vector<WorkloadPlan>& plans,size_t requests,double margin=.03){
    if(!requests||!std::isfinite(margin)||margin<0||margin>.2)throw std::invalid_argument("workload");
    std::set<std::string> names;double fastest=INFINITY;
    for(const auto& p:plans){
        if(p.name.empty()||!names.insert(p.name).second||!p.nodes||!p.requests||!std::isfinite(p.seconds)||p.seconds<=0)throw std::invalid_argument("plan");
        if(p.feasible&&p.requests==requests)fastest=std::min(fastest,p.seconds);
    }
    if(!std::isfinite(fastest))throw std::runtime_error("no feasible measured plan");
    const WorkloadPlan* best=nullptr;
    for(const auto& p:plans)if(p.feasible&&p.requests==requests&&p.seconds<=fastest*(1+margin)){
        if(!best||p.nodes<best->nodes||(p.nodes==best->nodes&&p.seconds<best->seconds)||(p.nodes==best->nodes&&p.seconds==best->seconds&&p.name<best->name))best=&p;
    }
    return *best;
}
}
