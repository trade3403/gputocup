#include "../engine/native/fp32_isa_study.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace cpu_native;
int main(){
    std::mt19937 rng(44);
    for(int t=0;t<120;++t){
        MatmulShape s{1+rng()%23,1+rng()%145,1+rng()%301};
        if(t%5==0)s.m=1;
        std::vector<float> a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(packed_workspace);
        for(auto* v:{&a,&w})for(auto& x:*v)x=static_cast<float>(static_cast<int>(rng()%1000)-500)/1009.f;
        fp32_direct(s,a.data(),w.data(),ref.data());
        for(bool wide:{false,true})for(bool fused:{false,true}){
            if(!isa_available(wide,fused))continue;
            fp32_isa_study(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size(),wide,fused);
            if(!fused)assert(std::memcmp(c.data(),ref.data(),c.size()*sizeof(float))==0);
            for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
                double sum=0;
                for(std::size_t k=0;k<s.k;++k)sum+=static_cast<double>(a[i*s.k+k])*w[j*s.k+k];
                assert(std::isfinite(c[i*s.n+j])&&std::abs(c[i*s.n+j]-sum)<=0.0002+0.00002*std::abs(sum));
            }
        }
    }
}
