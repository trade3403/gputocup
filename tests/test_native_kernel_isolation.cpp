#include "../engine/native/fp32_kernel_isolation.hpp"
#include <random>
#include <cassert>
#include <cstring>
using namespace cpu_native;
int main(){std::mt19937 rng(55);for(int t=0;t<120;++t){MatmulShape s{1+rng()%25,1+rng()%145,1+rng()%301};std::vector<float>a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(packed_workspace);for(auto*v:{&a,&w})for(auto&x:*v)x=float(int(rng()%1000)-500)/1009.f;KernelTimes times;fp32_direct(s,a.data(),w.data(),ref.data());isolated<false,true>(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size(),times);assert(!std::memcmp(c.data(),ref.data(),c.size()*4));isolated<true,false>(s,a.data(),w.data(),ref.data(),scratch.data(),scratch.size(),times);isolated<true,true>(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size(),times);assert(!std::memcmp(c.data(),ref.data(),c.size()*4));}}
