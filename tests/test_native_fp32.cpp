#include "../engine/native/fp32_matmul.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
using namespace cpu_native;
int main(){
    std::mt19937 rng(42);
    for(int t=0;t<120;++t){
        MatmulShape s{1+rng()%19,1+rng()%99,1+rng()%131};
        std::vector<float> a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(16384);
        for(auto& v:a)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        for(auto& v:w)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        fp32_direct(s,a.data(),w.data(),ref.data());
        for(auto cap:{0u,256u,4096u,16384u}){
            auto tile=select_tile(s,64*1024,cap);
            fp32_blocked(s,a.data(),w.data(),c.data(),tile,scratch.data(),cap);
            assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
        }
        fp32_blocked(s,a.data(),w.data(),c.data(),{std::min(s.n,std::size_t(17)),std::min(s.k,std::size_t(31)),false},scratch.data(),scratch.size());
        assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
    }
    bool rejected=false;try{validate_shape({0,1,1});}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    rejected=false;try{validate_shape({std::numeric_limits<std::size_t>::max(),2,2});}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    float a[4]{},w[4]{},c[4]{},scratch[1]{};
    rejected=false;try{fp32_blocked({2,2,2},a,w,c,{2,2,false},scratch,1);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
}
