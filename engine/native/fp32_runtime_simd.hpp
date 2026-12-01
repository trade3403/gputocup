#pragma once
// x86-64 portable baseline. AVX code is in a separately compiled translation
// unit so unsupported processors never execute AVX during dispatch.
#include "fp32_matmul.hpp"
#include <immintrin.h>
#include <cstdlib>
#include <string>
#ifdef _MSC_VER
#include <intrin.h>
#endif
namespace cpu_native {
enum class RuntimeIsa { legacy, sse2, avx };
inline bool runtime_avx_available(){
#ifdef _MSC_VER
    int r[4]{};__cpuid(r,1);
    return (r[2]&(1<<27))&&(r[2]&(1<<28))&&((_xgetbv(0)&6)==6);
#else
    return __builtin_cpu_supports("avx");
#endif
}
inline RuntimeIsa runtime_isa(){
    static const RuntimeIsa selected=[]{
        const char* p=std::getenv("GPUCPU_FP32_ISA");
        std::string mode=p?p:"legacy";
        if(mode=="legacy")return RuntimeIsa::legacy;
        if(mode=="sse2")return RuntimeIsa::sse2;
        if(mode=="auto")return runtime_avx_available()?RuntimeIsa::avx:RuntimeIsa::sse2;
        if(mode=="avx"&&runtime_avx_available())return RuntimeIsa::avx;
        throw std::invalid_argument("GPUCPU_FP32_ISA unavailable or invalid");
    }();
    return selected;
}
inline const char* runtime_isa_name(){
    switch(runtime_isa()){
        case RuntimeIsa::avx:return "avx";
        case RuntimeIsa::sse2:return "sse2";
        default:return "legacy";
    }
}
void strict_avx_slice(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end);
inline void strict_sse2_slice(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    size_t j=begin;
    for(;end-j>=4;j+=4){
        for(size_t i=0;i<s.m;i+=4){
            const size_t nr=std::min<size_t>(4,s.m-i);
            __m128 acc[4];for(size_t r=0;r<nr;++r)acc[r]=_mm_setzero_ps();
            size_t k=0;
            for(;s.k-k>=4;k+=4){
                __m128 x0=_mm_loadu_ps(w+j*s.k+k),x1=_mm_loadu_ps(w+(j+1)*s.k+k);
                __m128 x2=_mm_loadu_ps(w+(j+2)*s.k+k),x3=_mm_loadu_ps(w+(j+3)*s.k+k);
                _MM_TRANSPOSE4_PS(x0,x1,x2,x3);
                const __m128 x[4]={x0,x1,x2,x3};
                for(size_t p=0;p<4;++p)
                    for(size_t r=0;r<nr;++r)acc[r]=_mm_add_ps(acc[r],_mm_mul_ps(_mm_set1_ps(a[(i+r)*s.k+k+p]),x[p]));
            }
            for(;k<s.k;++k){
                auto x=_mm_setr_ps(w[j*s.k+k],w[(j+1)*s.k+k],w[(j+2)*s.k+k],w[(j+3)*s.k+k]);
                for(size_t r=0;r<nr;++r)acc[r]=_mm_add_ps(acc[r],_mm_mul_ps(_mm_set1_ps(a[(i+r)*s.k+k]),x));
            }
            for(size_t r=0;r<nr;++r)_mm_storeu_ps(c+(i+r)*s.n+j,acc[r]);
        }
    }
    for(size_t i=0;i<s.m;++i)for(size_t q=j;q<end;++q){
        float v=0;for(size_t k=0;k<s.k;++k)v+=a[i*s.k+k]*w[q*s.k+k];c[i*s.n+q]=v;
    }
}
inline void runtime_strict_slice(MatmulShape s,const float* a,const float* w,float* c,size_t begin,size_t end){
    if(runtime_isa()==RuntimeIsa::avx)strict_avx_slice(s,a,w,c,begin,end);
    else strict_sse2_slice(s,a,w,c,begin,end);
}
}
