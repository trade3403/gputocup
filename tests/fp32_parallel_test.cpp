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
        const MatmulShape cases[]={{1,896,896},{1,1519,897},{5,513,1025},{3,129,2049},{2,17,9},{1,31,7},{1,33,9000},{1,151936,32},{5,128,897},{3,16,19},{1,16,1},{2,64,7}};
        for(size_t threads:{1u,2u,4u,8u}){
            StrictFp32Pool pool(threads);
            for(auto s:cases){
                std::vector<float>a(s.m*s.k),w(s.n*s.k),ref(s.m*s.n),got(ref.size());
                auto fill=[&](auto&v){for(auto&x:v)x=float(int(rng()%201)-100)/101;};fill(a);fill(w);
                strict_decode_fused(s,a.data(),w.data(),ref.data());
#ifdef GPUCPU_RUNTIME_SIMD
                if(runtime_isa()!=RuntimeIsa::legacy&&s.n%16==0){
                    auto packed=w;pack16_inplace(packed,s.n,s.k);
                    std::vector<float> row(s.k);
                    for(size_t j:{size_t(0),s.n-1}){
                        packed16_read_row(packed.data(),s.k,j,row.data());
                        if(std::memcmp(row.data(),w.data()+j*s.k,s.k*sizeof(float)))return 4;
                    }
                    pool.run(s,a.data(),packed.data(),got.data(),true);
                    if(std::memcmp(ref.data(),got.data(),ref.size()*sizeof(float)))return 5;
                }
#endif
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
