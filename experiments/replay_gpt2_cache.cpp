#include "../engine/native/gpt2_cache.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
using namespace cpu_native;
std::vector<float> read(std::string name,size_t n){std::vector<float> v(n);std::ifstream f("results/block/"+name+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float))||f.peek()!=EOF)throw std::runtime_error("fixture");return v;}
Linear load(std::string name,size_t w,size_t b){return {read(name+"w",w),read(name+"b",b)};}
int main(){configure_blas_threads(1);constexpr size_t d=768;GPT2Block p{load("qkv",3*d*d,3*d),load("proj",d*d,d),load("fc",4*d*d,4*d),load("out",4*d*d,d),load("ln1",d,d),load("ln2",d,d)};
 auto x=read("x16",16*d),r=read("ref16",16*d);
 for(int mode=0;mode<3;++mode)for(size_t chunk:{1,4,16}){
 KVCache cache(16);double err=0;auto start=std::chrono::steady_clock::now();
 for(size_t i=0;i<16;i+=chunk){std::vector<float> a(x.begin()+i*d,x.begin()+(i+chunk)*d);auto b=mode==0?Backend::strict:mode==1?Backend::openblas:candidate_backend(chunk);auto y=gpt2_cached(a,p,chunk,b,cache);
 for(size_t j=0;j<y.size();++j){double e=std::abs(double(y[j])-r[i*d+j]);err=std::max(err,e);if(!std::isfinite(y[j])||e>0.002+0.0002*std::abs(r[i*d+j]))return 1;}}
 if(cache.used!=16)return 2;
 bool rejected=false;try{gpt2_cached(std::vector<float>(d),p,1,Backend::strict,cache);}catch(const std::invalid_argument&){rejected=true;}if(!rejected||cache.used!=16)return 3;
 std::cout<<"mode="<<mode<<" chunk="<<chunk<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" max_abs="<<err<<" cache_bytes="<<2*cache.capacity*d*sizeof(float)<<"\n";cache.reset();if(cache.used)return 4;
 }
}
