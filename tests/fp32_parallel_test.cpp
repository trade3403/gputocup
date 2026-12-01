#include "../engine/native/fp32_parallel.hpp"
#include <cstring>
#include <iostream>
#include <random>
using namespace cpu_native;
int main(){
    try{
#ifdef GPUCPU_RUNTIME_SIMD
        std::cout<<"V82_ISA="<<runtime_isa_name()<<std::endl;
#endif
        std::mt19937 rng(42);
        const MatmulShape cases[]={{1,896,896},{1,1519,897},{5,513,1025},{3,129,2049},{2,17,9},{1,31,7},{1,33,9000},{1,151936,32}};
        for(size_t threads:{1u,2u,4u,8u}){
            StrictFp32Pool pool(threads);
            for(auto s:cases){
                std::vector<float>a(s.m*s.k),w(s.n*s.k),ref(s.m*s.n),got(ref.size());
                auto fill=[&](auto&v){for(auto&x:v)x=float(int(rng()%201)-100)/101;};fill(a);fill(w);
                strict_decode_fused(s,a.data(),w.data(),ref.data());
                for(int round=0;round<3;++round){
                    std::fill(got.begin(),got.end(),-999);
                    pool.run(s,a.data(),w.data(),got.data());
                    if(std::memcmp(ref.data(),got.data(),ref.size()*sizeof(float)))return 1;
                }
            }
        }
        bool rejected=false;try{StrictFp32Pool invalid(0);}catch(const std::invalid_argument&){rejected=true;}
        if(!rejected)return 2;
        std::cout<<"PARALLEL_STRICT_BITEXACT_PASS\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 3;}
}
