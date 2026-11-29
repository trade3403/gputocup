#include "../engine/native/gpt2_block.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
using namespace cpu_native;
std::vector<float> read(std::string name,size_t n){std::vector<float> v(n);std::ifstream f("results/block/"+name+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float))||f.peek()!=EOF)throw std::runtime_error("fixture");return v;}
Linear load(std::string name,size_t w,size_t b){return {read(name+"w",w),read(name+"b",b)};}
int main(){configure_blas_threads(1);constexpr size_t d=768;GPT2Block p{load("qkv",3*d*d,3*d),load("proj",d*d,d),load("fc",4*d*d,4*d),load("out",4*d*d,d),load("ln1",d,d),load("ln2",d,d)};
 for(size_t t:{1,4,16}){auto x=read("x"+std::to_string(t),t*d),r=read("ref"+std::to_string(t),t*d);
 for(auto b:{Backend::openblas,Backend::strict}){std::vector<double> times;double maxerr=0;
 for(int trial=0;trial<5;++trial){auto start=std::chrono::steady_clock::now();auto y=gpt2_block(x,p,t,b);auto end=std::chrono::steady_clock::now();if(trial)times.push_back(std::chrono::duration<double>(end-start).count());
 for(size_t i=0;i<y.size();++i){double e=std::abs(double(y[i])-r[i]);maxerr=std::max(maxerr,e);if(!std::isfinite(y[i])||e>0.002+0.0002*std::abs(r[i])){std::cerr<<"mismatch "<<t<<" "<<i<<" "<<e<<"\n";return 1;}}}
 std::sort(times.begin(),times.end());std::cout<<"tokens="<<t<<" backend="<<(b==Backend::openblas?"openblas":"strict")<<" median_seconds="<<(times[1]+times[2])/2<<" max_abs="<<maxerr<<"\n";}}
}
