#include "../engine/native/fp32_packed.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace cpu_native;
int main(){
    std::mt19937 rng(43);
    for(int t=0;t<160;++t){
        MatmulShape s{1+rng()%25,1+rng()%145,1+rng()%301};
        if(t%5==0)s.m=1;
        std::vector<float> a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(packed_workspace);
        for(auto& v:a)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        for(auto& v:w)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        fp32_direct(s,a.data(),w.data(),ref.data());
        PackedWeights pw(s,w.data(),packed_weight_elements(s)*sizeof(float));
        fp32_packed(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size());
        assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
        fp32_packed(s,a.data(),nullptr,c.data(),scratch.data(),scratch.size(),&pw);
        assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
        bool rejected=false;
        try{PackedWeights bad(s,w.data(),pw.bytes()-1);}catch(const std::bad_alloc&){rejected=true;}
        assert(rejected);
        rejected=false;
        try{fp32_packed(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size()-1);}catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    }
}
