#include "../engine/native/fp32_backend.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>
#include <sys/resource.h>
using namespace cpu_native;
std::vector<float> read(const char* name,size_t n){
 std::vector<float> v(n);std::ifstream f(std::string("results/model/")+name+".bin",std::ios::binary);
 if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float))||f.peek()!=EOF)throw std::runtime_error("fixture size");return v;
}
int main(){
 configure_blas_threads(1);MatmulShape s{4,2304,768};
 auto a=read("a",s.m*s.k),w=read("w",s.n*s.k),r=read("reference",s.m*s.n);std::vector<float> c(r.size());
 for(auto backend:{Backend::openblas,Backend::strict}){
 std::vector<double> times;double maxerr=0;
 for(int i=0;i<7;++i){auto start=std::chrono::steady_clock::now();backend_matmul(s,a.data(),w.data(),c.data(),backend);auto end=std::chrono::steady_clock::now();if(i>=2)times.push_back(std::chrono::duration<double>(end-start).count());
 for(size_t j=0;j<c.size();++j){double e=std::abs(double(c[j])-r[j]);if(!std::isfinite(c[j])||e>0.001+0.0001*std::abs(r[j]))return 1;maxerr=std::max(maxerr,e);}}
 std::sort(times.begin(),times.end());rusage u{};getrusage(RUSAGE_SELF,&u);
 std::cout<<(backend==Backend::openblas?"openblas":"strict")<<" median_seconds="<<times[2]<<" max_abs_reference="<<maxerr<<" cumulative_peak_rss_kib="<<u.ru_maxrss<<"\n";
 }
}
