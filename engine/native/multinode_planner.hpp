#pragma once
#include "partition_planner.hpp"
namespace cpu_native {
struct MultiPlan {std::vector<size_t> ends;double latency_ms;};
inline MultiPlan plan_nodes(const std::vector<NodeProfile>& nodes,const std::vector<double>& links){
 size_t m=nodes.size();if(!m||links.size()!=m-1)throw std::invalid_argument("nodes");size_t n=nodes[0].layer_bytes.size();if(n<m)throw std::invalid_argument("layers");
 auto valid=[](double x){return std::isfinite(x)&&x>=0;};
 for(double x:links)if(!valid(x))throw std::invalid_argument("link");
 for(auto& p:nodes){if(p.layer_bytes.size()!=n||p.layer_ms.size()!=n||!valid(p.fixed_ms))throw std::invalid_argument("profile");for(double x:p.layer_ms)if(!valid(x))throw std::invalid_argument("time");}
 const double inf=std::numeric_limits<double>::infinity();std::vector<double> prev(n+1,inf),next(n+1,inf);prev[0]=0;
 std::vector<std::vector<size_t>> parent(m,std::vector<size_t>(n+1,n+1));
 for(size_t j=0;j<m;++j){auto& p=nodes[j];std::fill(next.begin(),next.end(),inf);
 for(size_t a=j;a<n;++a){if(!std::isfinite(prev[a])||p.fixed>p.budget)continue;uint64_t bytes=p.fixed;double t=prev[a]+p.fixed_ms+(j?links[j-1]:0);
 for(size_t b=a+1;b<=n-(m-j-1);++b){if(p.layer_bytes[b-1]>p.budget-bytes)break;bytes+=p.layer_bytes[b-1];t+=p.layer_ms[b-1];if(t<next[b]){next[b]=t;parent[j][b]=a;}}}prev.swap(next);}
 if(!std::isfinite(prev[n]))throw std::runtime_error("no feasible partition");MultiPlan out{std::vector<size_t>(m),prev[n]};size_t b=n;for(size_t j=m;j-->0;){out.ends[j]=b;b=parent[j][b];}return out;
}
}
