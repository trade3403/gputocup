#include "../engine/native/multinode_planner.hpp"
#include <cassert>
#include <random>
#include <functional>
#include <iostream>
using namespace cpu_native;
int main(){std::mt19937 g(42);for(int trial=0;trial<10000;++trial){size_t n=2+g()%9,m=1+g()%std::min(n,size_t(5));std::vector<NodeProfile> p(m);std::vector<double> links(m-1);for(auto& x:links)x=g()%10;for(auto& x:p){x.budget=5+g()%80;x.fixed=g()%8;x.fixed_ms=g()%8;for(size_t i=0;i<n;++i){x.layer_bytes.push_back(1+g()%15);x.layer_ms.push_back(1+g()%20);}}
 double best=INFINITY;std::function<void(size_t,size_t,double)> walk=[&](size_t j,size_t a,double t){if(j==m){if(a==n)best=std::min(best,t);return;}auto& x=p[j];uint64_t b=x.fixed;t+=x.fixed_ms+(j?links[j-1]:0);for(size_t k=a;k<n;++k){b+=x.layer_bytes[k];t+=x.layer_ms[k];if(b>x.budget)break;walk(j+1,k+1,t);}};walk(0,0,0);
 try{auto r=plan_nodes(p,links);assert(r.latency_ms==best);size_t a=0;double t=0;for(size_t j=0;j<m;++j){assert(r.ends[j]>a&&r.ends[j]<=n);uint64_t b=p[j].fixed;t+=p[j].fixed_ms+(j?links[j-1]:0);for(;a<r.ends[j];++a){b+=p[j].layer_bytes[a];t+=p[j].layer_ms[a];}assert(b<=p[j].budget);}assert(a==n&&t==best);}catch(const std::runtime_error&){assert(!std::isfinite(best));}}
 std::cout<<"10000 multi-node exhaustive oracle cases passed\n";}
