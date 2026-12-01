// Isolated AVX2/FMA object. All storage and accumulation remains FP32.
// Four independent K accumulators for decode reduce dependency latency;
// unlike strict mode this deliberately changes rounding/reduction order.
#include "fp32_matmul.hpp"
#include <immintrin.h>
namespace cpu_native {
template<bool Prefetch>
static void decode16(MatmulShape s,const float* a,const float* b,float* c){
    __m256 l[4],h[4];for(int u=0;u<4;++u)l[u]=h[u]=_mm256_setzero_ps();
    size_t k=0;
    for(;s.k-k>=4;k+=4){
        if constexpr(Prefetch){if(s.k-k>16)_mm_prefetch(reinterpret_cast<const char*>(b+(k+16)*16),_MM_HINT_T0);}
        for(int u=0;u<4;++u){
            auto x=_mm256_set1_ps(a[k+u]);auto p=b+(k+u)*16;
            l[u]=_mm256_fmadd_ps(x,_mm256_loadu_ps(p),l[u]);
            h[u]=_mm256_fmadd_ps(x,_mm256_loadu_ps(p+8),h[u]);
        }
    }
    for(;k<s.k;++k){
        auto x=_mm256_set1_ps(a[k]);l[0]=_mm256_fmadd_ps(x,_mm256_loadu_ps(b+k*16),l[0]);
        h[0]=_mm256_fmadd_ps(x,_mm256_loadu_ps(b+k*16+8),h[0]);
    }
    _mm256_storeu_ps(c,_mm256_add_ps(_mm256_add_ps(l[0],l[1]),_mm256_add_ps(l[2],l[3])));
    _mm256_storeu_ps(c+8,_mm256_add_ps(_mm256_add_ps(h[0],h[1]),_mm256_add_ps(h[2],h[3])));
}
template<size_t R,bool Prefetch>
static void prefill16(MatmulShape s,const float* a,const float* b,float* c,size_t i,size_t j){
    __m256 acc[R][2];
    for(size_t r=0;r<R;++r)acc[r][0]=acc[r][1]=_mm256_setzero_ps();
    for(size_t k=0;k<s.k;++k){
        if constexpr(Prefetch){if(k%4==0&&s.k-k>16)_mm_prefetch(reinterpret_cast<const char*>(b+(k+16)*16),_MM_HINT_T0);}
        auto lo=_mm256_loadu_ps(b+k*16),hi=_mm256_loadu_ps(b+k*16+8);
        for(size_t r=0;r<R;++r){
            auto x=_mm256_set1_ps(a[(i+r)*s.k+k]);acc[r][0]=_mm256_fmadd_ps(x,lo,acc[r][0]);acc[r][1]=_mm256_fmadd_ps(x,hi,acc[r][1]);
        }
    }
    for(size_t r=0;r<R;++r){_mm256_storeu_ps(c+(i+r)*s.n+j,acc[r][0]);_mm256_storeu_ps(c+(i+r)*s.n+j+8,acc[r][1]);}
}
template<bool Prefetch>
static void execute(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    for(size_t j=begin;j<end;j+=16){
        auto b=w+j*s.k;
        if(s.m==1){decode16<Prefetch>(s,a,b,c+j);continue;}
        size_t i=0;
        for(;s.m-i>=4;i+=4)prefill16<4,Prefetch>(s,a,b,c,i,j);
        for(;s.m-i>=2;i+=2)prefill16<2,Prefetch>(s,a,b,c,i,j);
        if(i<s.m)prefill16<1,Prefetch>(s,a,b,c,i,j);
    }
    _mm256_zeroupper();
}
void v95_packed16_fma(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end,bool prefetch){
    if(prefetch)execute<true>(s,a,w,c,begin,end);else execute<false>(s,a,w,c,begin,end);
}
}
