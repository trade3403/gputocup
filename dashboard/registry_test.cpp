#include "registry.hpp"
#include <iostream>
int main(){
 using namespace dashboard;using namespace std::chrono;
 Registry r;auto t=Clock::now();const auto g=1ULL<<30;
 if(!r.record_verified({"a","linux",4,8*g,6*g},t))return 1;
 if(!r.record_verified({"b","windows",8,16*g,10*g},t))return 2;
 auto s=r.totals(t);if(s.nodes!=2||s.threads!=12||s.total!=24*g||s.available!=16*g)return 3;
 if(!r.record_verified({"a","linux",4,8*g,5*g},t+seconds(3)))return 4;
 if(r.record_verified({"a","linux",4,8*g,9*g},t+seconds(4)))return 5;
 if(r.record_verified({"a","linux",4,8*g,6*g},t))return 6;
 s=r.totals(t+seconds(15));if(s.nodes!=1||s.available!=5*g)return 7;
 r.expire(t+seconds(18));if(r.totals(t+seconds(18)).nodes)return 8;
 std::cout<<"registry tests passed\n";
}
