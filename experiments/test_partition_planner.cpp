#include "../engine/native/partition_planner.hpp"
#include <cassert>
#include <iostream>
#include <random>
using namespace cpu_native;
int main(){
 NodeProfile a{500,150,5,std::vector<uint64_t>(12,27),std::vector<double>(12,1)},b{500,8,0,std::vector<uint64_t>(12,27),std::vector<double>(12,1)};
 assert(plan_partition(a,b,.1).split==3);
 a.budget=260;b.budget=240;assert(plan_partition(a,b,.1).split==4);
 a.budget=b.budget=500;a.layer_ms.assign(12,2);assert(plan_partition(a,b,.1).split==1);
 a.layer_ms.assign(12,.5);assert(plan_partition(a,b,.1).split==11);
 a.budget=149;try{plan_partition(a,b,0);return 1;}catch(const std::runtime_error&){}
 std::mt19937 rng(42);
 for(int trial=0;trial<10000;++trial){
 a.budget=150+rng()%400;b.budget=8+rng()%400;
 for(int i=0;i<12;++i){a.layer_ms[i]=1+rng()%20;b.layer_ms[i]=1+rng()%20;a.layer_bytes[i]=1+rng()%50;b.layer_bytes[i]=1+rng()%50;}
 size_t expected=0;double cost=1e100;uint64_t peak=UINT64_MAX;
 for(size_t k=1;k<12;++k){uint64_t x=150,y=8;double t=5;
 for(size_t i=0;i<k;++i){x+=a.layer_bytes[i];t+=a.layer_ms[i];}
 for(size_t i=k;i<12;++i){y+=b.layer_bytes[i];t+=b.layer_ms[i];}
 if(x<=a.budget&&y<=b.budget&&(t<cost||(t==cost&&std::max(x,y)<peak))){expected=k;cost=t;peak=std::max(x,y);}}
 try{auto p=plan_partition(a,b,0);assert(expected&&p.split==expected&&p.latency_ms==cost);}catch(const std::runtime_error&){assert(!expected);}
 }
 std::cout<<"10000 randomized profiles and edge cases passed\n";
}
