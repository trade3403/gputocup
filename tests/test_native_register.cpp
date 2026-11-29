#include "../engine/native/fp32_register.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
using namespace cpu_native;
int main(){
    std::mt19937 rng(33);
    for(int t=0;t<160;++t){
        MatmulShape s{1+rng()%17,1+rng()%137,1+rng()%259};
        if(t%5==0)s.m=1;
        std::vector<float> a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(4096);
        for(auto& v:a)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        for(auto& v:w)v=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        fp32_direct(s,a.data(),w.data(),ref.data());
        for(bool wide:{false,true})
            for(auto n:{17u,32u,64u}){
                MatmulTile tile{std::min<std::size_t>(n,s.n),std::min<std::size_t>(63,s.k),false};
                fp32_register(s,a.data(),w.data(),c.data(),tile,scratch.data(),scratch.size(),false,wide);
                assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
                fp32_register(s,a.data(),w.data(),c.data(),tile,scratch.data(),scratch.size(),true,wide);
                for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
                    double sum=0;
                    for(std::size_t k=0;k<s.k;++k)sum+=static_cast<double>(a[i*s.k+k])*w[j*s.k+k];
                    assert(std::isfinite(c[i*s.n+j])&&std::abs(c[i*s.n+j]-sum)<=0.0002+0.00002*std::abs(sum));
                }
            }
    }
    float a[4]{},w[4]{},c[4]{},scratch[1]{};
    bool rejected=false;
    try{fp32_register({2,2,2},a,w,c,{2,2,false},scratch,1,false,true);}
    catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
}
