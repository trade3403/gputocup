#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <algorithm>
namespace cpu_native {
struct NodeProfile {
 uint64_t budget, fixed;
 double fixed_ms;
 std::vector<uint64_t> layer_bytes;
 std::vector<double> layer_ms;
};
struct PartitionPlan {size_t split;uint64_t bytes_a,bytes_b;double latency_ms;};
inline PartitionPlan plan_partition(const NodeProfile& a,const NodeProfile& b,double link_ms){
 size_t n=a.layer_bytes.size();
 if(n<2||b.layer_bytes.size()!=n||a.layer_ms.size()!=n||b.layer_ms.size()!=n)throw std::invalid_argument("profile shape");
 auto valid=[](double x){return std::isfinite(x)&&x>=0;};
 if(!valid(link_ms)||!valid(a.fixed_ms)||!valid(b.fixed_ms))throw std::invalid_argument("latency");
 for(size_t i=0;i<n;++i)if(!valid(a.layer_ms[i])||!valid(b.layer_ms[i]))throw std::invalid_argument("layer latency");
 PartitionPlan best{0,0,0,std::numeric_limits<double>::infinity()};
 for(size_t k=1;k<n;++k){
 uint64_t x=a.fixed,y=b.fixed;double t=a.fixed_ms+b.fixed_ms+link_ms;
 bool feasible=x<=a.budget&&y<=b.budget;
 for(size_t i=0;i<n&&feasible;++i){
 const auto& p=i<k?a:b;auto& used=i<k?x:y;
 if(p.layer_bytes[i]>p.budget-used){feasible=false;break;}
 used+=p.layer_bytes[i];t+=p.layer_ms[i];
 }
 if(!feasible||!std::isfinite(t))continue;
 if(t<best.latency_ms||(t==best.latency_ms&&std::max(x,y)<std::max(best.bytes_a,best.bytes_b)))best={k,x,y,t};
 }
 if(!best.split)throw std::runtime_error("no feasible partition");
 return best;
}
}
