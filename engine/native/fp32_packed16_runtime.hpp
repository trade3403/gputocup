#pragma once
#include "fp32_runtime_simd.hpp"
#include <vector>
namespace cpu_native {
// Block of 16 output rows becomes K-major. Same number of FP32 elements;
// one block of temporary storage, no full-model duplicate or padding.
inline void pack16_inplace(std::vector<float>& w,size_t n,size_t k){
    if(n%16||w.size()!=checked_elements(n,k))throw std::invalid_argument("packed16 dimensions");
    std::vector<float> tile(16*k);
    for(size_t j=0;j<n;j+=16){
        float* base=w.data()+j*k;
        for(size_t p=0;p<k;++p)for(size_t lane=0;lane<16;++lane)tile[p*16+lane]=base[lane*k+p];
        std::copy(tile.begin(),tile.end(),base);
    }
}
inline void packed16_read_row(const float* w,size_t k,size_t row,float* dst){
    const float* base=w+(row/16)*16*k+row%16;
    for(size_t p=0;p<k;++p)dst[p]=base[p*16];
}
void strict_packed16_avx(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end);
template<size_t R>
inline void packed16_sse2_rows(MatmulShape s,const float* a,const float* b,float* c,size_t i,size_t j){
    __m128 acc[R][4];
    for(size_t r=0;r<R;++r)for(size_t v=0;v<4;++v)acc[r][v]=_mm_setzero_ps();
    for(size_t k=0;k<s.k;++k){
        const float* p=b+k*16;
        const __m128 b0=_mm_loadu_ps(p),b1=_mm_loadu_ps(p+4),b2=_mm_loadu_ps(p+8),b3=_mm_loadu_ps(p+12);
        for(size_t r=0;r<R;++r){
            const auto x=_mm_set1_ps(a[(i+r)*s.k+k]);
            acc[r][0]=_mm_add_ps(acc[r][0],_mm_mul_ps(x,b0));acc[r][1]=_mm_add_ps(acc[r][1],_mm_mul_ps(x,b1));
            acc[r][2]=_mm_add_ps(acc[r][2],_mm_mul_ps(x,b2));acc[r][3]=_mm_add_ps(acc[r][3],_mm_mul_ps(x,b3));
        }
    }
    for(size_t r=0;r<R;++r)for(size_t v=0;v<4;++v)_mm_storeu_ps(c+(i+r)*s.n+j+v*4,acc[r][v]);
}
inline void strict_packed16_sse2(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    for(size_t j=begin;j<end;j+=16){
        const float* b=w+j*s.k;
        size_t i=0;
        for(;s.m-i>=2;i+=2)packed16_sse2_rows<2>(s,a,b,c,i,j);
        if(i<s.m)packed16_sse2_rows<1>(s,a,b,c,i,j);
    }
}
#ifdef GPUCPU_V95_FMA
// Feature checks are in the baseline TU. The candidate object alone is
// compiled for AVX2/FMA. No FMA instruction executes on unsupported hardware.
inline bool v95_fma_available(){
    if(!runtime_avx_available())return false;
#ifdef _MSC_VER
    int r[4]{};__cpuid(r,0);if(r[0]<7)return false;
    __cpuid(r,1);if(!(r[2]&(1<<12)))return false;
    __cpuidex(r,7,0);return (r[1]&(1<<5))!=0;
#else
    return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
#endif
}
enum class PackedKernel { strict, fma, prefetch };
inline PackedKernel v95_kernel(){
    static const auto choice=[]{
        const char* p=std::getenv("GPUCPU_V95_KERNEL");std::string s=p?p:"strict";
        if(s=="strict")return PackedKernel::strict;
        if((s=="fma"||s=="prefetch")&&runtime_isa()==RuntimeIsa::avx&&v95_fma_available())
            return s=="fma"?PackedKernel::fma:PackedKernel::prefetch;
        if(s=="auto")return runtime_isa()==RuntimeIsa::avx&&v95_fma_available()?PackedKernel::fma:PackedKernel::strict;
        throw std::invalid_argument("V95 kernel unavailable or invalid");
    }();return choice;
}
inline const char* v95_kernel_name(){
    switch(v95_kernel()){case PackedKernel::fma:return "fma";case PackedKernel::prefetch:return "prefetch";default:return "strict";}
}
void v95_packed16_fma(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end,bool prefetch);
#endif
inline void strict_packed16_slice(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
#ifdef GPUCPU_V95_FMA
    if(v95_kernel()!=PackedKernel::strict){v95_packed16_fma(s,a,w,c,begin,end,v95_kernel()==PackedKernel::prefetch);return;}
#endif
    if(runtime_isa()==RuntimeIsa::avx)strict_packed16_avx(s,a,w,c,begin,end);
    else strict_packed16_sse2(s,a,w,c,begin,end);
}
}
