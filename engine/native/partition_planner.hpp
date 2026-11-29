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
 // Prefix/suffix totals saturate at overflow, tracked separately from budgets.
 std::vector<uint64_t> suffix(n+1,b.fixed);std::vector<bool> ok(n+1,b.fixed<=b.budget);
 std::vector<long double> time(n+1,0);
 for(size_t i=n;i-->0;){ok[i]=ok[i+1]&&b.layer_bytes[i]<=b.budget-suffix[i+1];if(ok[i])suffix[i]=suffix[i+1]+b.layer_bytes[i];time[i]=time[i+1]+b.layer_ms[i];}
 uint64_t x=a.fixed;long double t=a.fixed_ms+b.fixed_ms+link_ms;
 for(size_t k=1;k<n;++k){if(x>a.budget||a.layer_bytes[k-1]>a.budget-x)break;x+=a.layer_bytes[k-1];t+=a.layer_ms[k-1];if(!ok[k])continue;double cost=double(t+time[k]);if(!std::isfinite(cost))continue;
 if(cost<best.latency_ms||(cost==best.latency_ms&&std::max(x,suffix[k])<std::max(best.bytes_a,best.bytes_b)))best={k,x,suffix[k],cost};}
 if(!best.split)throw std::runtime_error("no feasible partition");
 return best;
}
}
