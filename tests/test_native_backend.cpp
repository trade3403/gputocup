#include "../engine/native/fp32_backend.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
int main(){
 using namespace cpu_native;const char* env=std::getenv("OPENBLAS_NUM_THREADS");configure_blas_threads(env?std::stoi(env):1);
 for(size_t m:{1,17,77,256})for(size_t n:{7,257,768})for(size_t k:{9,129,768}){
 MatmulShape s{m,n,k};std::vector<float>a(m*k),w(n*k),c(m*n),r(m*n),d(m*n);
 unsigned seed=42;for(auto* v:{&a,&w})for(auto& x:*v){seed=1664525u*seed+1013904223u;x=float(int(seed%1001)-500)/1009.f;}
 backend_matmul(s,a.data(),w.data(),c.data(),Backend::openblas);
 backend_matmul(s,a.data(),w.data(),r.data(),Backend::strict);
 for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){double ref=0;float f=0;for(size_t p=0;p<k;++p){ref+=double(a[i*k+p])*w[j*k+p];f+=a[i*k+p]*w[j*k+p];}
 if(std::memcmp(&f,&r[i*n+j],sizeof(float))||!std::isfinite(c[i*n+j])||std::abs(c[i*n+j]-ref)>0.0002+0.00002*std::abs(ref))return 1;}
 for(size_t j=0;j<n;){size_t width=std::min<size_t>(64,n-j);std::vector<float> out(m*width);backend_matmul({m,width,k},a.data(),w.data()+j*k,out.data(),Backend::openblas);for(size_t i=0;i<m;++i)std::copy_n(out.data()+i*width,width,d.data()+i*n+j);j+=width;}
 for(size_t i=0;i<c.size();++i)if(!std::isfinite(d[i])||std::abs(d[i]-c[i])>0.0004+0.00004*std::abs(c[i]))return 2;
 }
 std::cout<<"36 backend and local shard cases passed\n";
}
