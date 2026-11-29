#include "../engine/native/fp32_transpose_pack.hpp"
#include <random>
#include <cassert>
#include <cstring>
using namespace cpu_native;
int main(){std::mt19937 rng(77);for(int t=0;t<160;++t){MatmulShape s{1+rng()%39,1+rng()%193,1+rng()%301};std::vector<float>a(s.m*s.k),w(s.n*s.k),c(s.m*s.n),ref(c.size()),scratch(std::max(packed_workspace,reuse_workspace(s)));for(auto*v:{&a,&w})for(auto&x:*v)x=float(int(rng()%1000)-500)/1009.f;fp32_direct(s,a.data(),w.data(),ref.data());assert(fp32_transpose_reuse(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size()));assert(!std::memcmp(c.data(),ref.data(),c.size()*4));strict_small(s,a.data(),w.data(),c.data());assert(!std::memcmp(c.data(),ref.data(),c.size()*4));for(size_t j=0;j<s.n;j+=16){std::vector<float>x(16*s.k),y(x.size());transpose_pack(s,w.data(),j,0,s.k,x.data());pack_weight_tile(s,w.data(),j,0,s.k,y.data());assert(!std::memcmp(x.data(),y.data(),x.size()*4));}}}
