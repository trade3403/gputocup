// Compile this translation unit only with -mavx -mno-fma or /arch:AVX.
// Strict FP32: vector lanes are independent outputs; no reduction reassociation.
#include "fp32_matmul.hpp"
#include <immintrin.h>
namespace cpu_native {
void strict_avx_slice(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    size_t j=begin;
    for(;end-j>=8;j+=8){
        for(size_t i=0;i<s.m;i+=4){
            const size_t nr=std::min<size_t>(4,s.m-i);
            __m256 acc[4];for(size_t r=0;r<nr;++r)acc[r]=_mm256_setzero_ps();
            size_t k=0;
            for(;s.k-k>=8;k+=8){
                __m256 x[8],t[8],u[8];
                for(size_t q=0;q<8;++q)x[q]=_mm256_loadu_ps(w+(j+q)*s.k+k);
                for(size_t q=0;q<8;q+=2){t[q]=_mm256_unpacklo_ps(x[q],x[q+1]);t[q+1]=_mm256_unpackhi_ps(x[q],x[q+1]);}
                for(size_t q=0;q<8;q+=4){
                    u[q]=_mm256_shuffle_ps(t[q],t[q+2],0x44);
                    u[q+1]=_mm256_shuffle_ps(t[q],t[q+2],0xee);
                    u[q+2]=_mm256_shuffle_ps(t[q+1],t[q+3],0x44);
                    u[q+3]=_mm256_shuffle_ps(t[q+1],t[q+3],0xee);
                }
                for(size_t p=0;p<4;++p){
                    auto v=_mm256_permute2f128_ps(u[p],u[p+4],0x20);
                    for(size_t r=0;r<nr;++r)acc[r]=_mm256_add_ps(acc[r],_mm256_mul_ps(_mm256_set1_ps(a[(i+r)*s.k+k+p]),v));
                }
                for(size_t p=0;p<4;++p){
                    auto v=_mm256_permute2f128_ps(u[p],u[p+4],0x31);
                    for(size_t r=0;r<nr;++r)acc[r]=_mm256_add_ps(acc[r],_mm256_mul_ps(_mm256_set1_ps(a[(i+r)*s.k+k+p+4]),v));
                }
            }
            for(;k<s.k;++k){
                auto v=_mm256_setr_ps(w[j*s.k+k],w[(j+1)*s.k+k],w[(j+2)*s.k+k],w[(j+3)*s.k+k],w[(j+4)*s.k+k],w[(j+5)*s.k+k],w[(j+6)*s.k+k],w[(j+7)*s.k+k]);
                for(size_t r=0;r<nr;++r)acc[r]=_mm256_add_ps(acc[r],_mm256_mul_ps(_mm256_set1_ps(a[(i+r)*s.k+k]),v));
            }
            for(size_t r=0;r<nr;++r)_mm256_storeu_ps(c+(i+r)*s.n+j,acc[r]);
        }
    }
    for(size_t i=0;i<s.m;++i)for(size_t q=j;q<end;++q){float v=0;for(size_t k=0;k<s.k;++k)v+=a[i*s.k+k]*w[q*s.k+k];c[i*s.n+q]=v;}
    _mm256_zeroupper();
}
}

namespace cpu_native {
template<size_t R>
static void packed16_avx_rows(MatmulShape s,const float* a,const float* b,float* c,size_t i,size_t j){
    __m256 acc[R][2];
    for(size_t r=0;r<R;++r){acc[r][0]=_mm256_setzero_ps();acc[r][1]=_mm256_setzero_ps();}
    for(size_t k=0;k<s.k;++k){
        const auto b0=_mm256_loadu_ps(b+k*16),b1=_mm256_loadu_ps(b+k*16+8);
        for(size_t r=0;r<R;++r){
            const auto x=_mm256_set1_ps(a[(i+r)*s.k+k]);
            acc[r][0]=_mm256_add_ps(acc[r][0],_mm256_mul_ps(x,b0));
            acc[r][1]=_mm256_add_ps(acc[r][1],_mm256_mul_ps(x,b1));
        }
    }
    for(size_t r=0;r<R;++r){
        _mm256_storeu_ps(c+(i+r)*s.n+j,acc[r][0]);_mm256_storeu_ps(c+(i+r)*s.n+j+8,acc[r][1]);
    }
}
void strict_packed16_avx(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    for(size_t j=begin;j<end;j+=16){
        const float* b=w+j*s.k;
        size_t i=0;
        for(;s.m-i>=4;i+=4)packed16_avx_rows<4>(s,a,b,c,i,j);
        for(;s.m-i>=2;i+=2)packed16_avx_rows<2>(s,a,b,c,i,j);
        if(i<s.m)packed16_avx_rows<1>(s,a,b,c,i,j);
    }
    _mm256_zeroupper();
}
}
