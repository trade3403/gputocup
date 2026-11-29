#include "../engine/native/fp32_fused_decode.hpp"
#include <cstring>
#include <iostream>
int main(){
 using namespace cpu_native;
 for(size_t m:{1,2,7})for(size_t n:{1,7,8,9,16,31,768})for(size_t k:{1,7,8,9,127,128,129,768}){
 MatmulShape s{m,n,k};std::vector<float>a(m*k),w(n*k),c(m*n),r(m*n);
 unsigned seed=123;for(auto* v:{&a,&w})for(auto& x:*v){seed=1664525u*seed+1013904223u;x=float(int(seed%2001)-1000)/1009.f;}
 strict_decode_fused(s,a.data(),w.data(),c.data());
 for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){float v=0;for(size_t p=0;p<k;++p)v+=a[i*k+p]*w[j*k+p];r[i*n+j]=v;}
 if(std::memcmp(c.data(),r.data(),c.size()*sizeof(float)))return 1;
 }
 std::cout<<"168 strict cases passed\n";
}
