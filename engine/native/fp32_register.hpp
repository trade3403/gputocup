#pragma once
// Independent register-resident FP32 microkernel. Build for target ISA; no runtime dispatch.
// Strict: no contraction, same ascending-K accumulation. Relaxed: explicit FP32 FMA and
// small-M vector dot reduction, requiring separate numerical/model validation.
#include "fp32_matmul.hpp"
#include <cmath>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
namespace cpu_native {
#if defined(__AVX2__) || defined(__AVX512F__)
struct Vec256 {
    using V=__m256;
    static constexpr std::size_t lanes=8;
    static V load(const float* p){return _mm256_loadu_ps(p);}
    static void store(float* p,V v){_mm256_storeu_ps(p,v);}
    static V splat(float x){return _mm256_set1_ps(x);}
    static V add(V a,V b){return _mm256_add_ps(a,b);}
    static float reduce(V a){
        auto t=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
        t=_mm_hadd_ps(t,t);t=_mm_hadd_ps(t,t);return _mm_cvtss_f32(t);
    }
    template<bool F> static V madd(V s,V a,V b){
#if defined(__FMA__)
        if constexpr(F)return _mm256_fmadd_ps(a,b,s);
#endif
        return _mm256_add_ps(s,_mm256_mul_ps(a,b));
    }
};
#endif
#if defined(__AVX512F__)
struct Vec512 {
    using V=__m512;
    static constexpr std::size_t lanes=16;
    static V load(const float* p){return _mm512_loadu_ps(p);}
    static void store(float* p,V v){_mm512_storeu_ps(p,v);}
    static V splat(float x){return _mm512_set1_ps(x);}
    static V add(V a,V b){return _mm512_add_ps(a,b);}
    static float reduce(V a){return _mm512_reduce_add_ps(a);}
    template<bool F> static V madd(V s,V a,V b){
        if constexpr(F)return _mm512_fmadd_ps(a,b,s);
        return _mm512_add_ps(s,_mm512_mul_ps(a,b));
    }
};
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
template<class T,bool F,std::size_t R,std::size_t B>
inline void register_tile(const float* a,const float* panel,float* c,
                          std::size_t lda,std::size_t ldb,std::size_t ldc,std::size_t nk){
    alignas(64) typename T::V acc[R][B];
    for(std::size_t i=0;i<R;++i)
        for(std::size_t j=0;j<B;++j)acc[i][j]=T::load(c+i*ldc+j*T::lanes);
    for(std::size_t p=0;p<nk;++p){
        alignas(64) typename T::V b[B];
        for(std::size_t j=0;j<B;++j)b[j]=T::load(panel+p*ldb+j*T::lanes);
        for(std::size_t i=0;i<R;++i){
            auto x=T::splat(a[i*lda+p]);
            for(std::size_t j=0;j<B;++j)acc[i][j]=T::template madd<F>(acc[i][j],x,b[j]);
        }
    }
    for(std::size_t i=0;i<R;++i)
        for(std::size_t j=0;j<B;++j)T::store(c+i*ldc+j*T::lanes,acc[i][j]);
}
template<class T>
inline float reduced_dot(const float* a,const float* b,std::size_t k){
    constexpr auto L=T::lanes;
    auto s0=T::splat(0),s1=s0,s2=s0,s3=s0;
    std::size_t p=0;
    for(;k-p>=4*L;p+=4*L){
        s0=T::template madd<true>(s0,T::load(a+p),T::load(b+p));
        s1=T::template madd<true>(s1,T::load(a+p+L),T::load(b+p+L));
        s2=T::template madd<true>(s2,T::load(a+p+2*L),T::load(b+p+2*L));
        s3=T::template madd<true>(s3,T::load(a+p+3*L),T::load(b+p+3*L));
    }
    for(;k-p>=L;p+=L)s0=T::template madd<true>(s0,T::load(a+p),T::load(b+p));
    float sum=T::reduce(T::add(T::add(s0,s1),T::add(s2,s3)));
    for(;p<k;++p)sum=std::fma(a[p],b[p],sum);
    return sum;
}
template<class T,bool F>
void register_matmul_impl(MatmulShape s,const float* a,const float* w,float* c,
                         MatmulTile tile,float* scratch,std::size_t capacity){
    if constexpr(F){
        if(s.m<=2){
            for(std::size_t i=0;i<s.m;++i)
                for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]=reduced_dot<T>(a+i*s.k,w+j*s.k,s.k);
            return;
        }
    }
    if(tile.direct){fp32_direct(s,a,w,c);return;}
    if(!scratch||!tile.n||!tile.k||tile.n>s.n||tile.k>s.k||tile.n>capacity/tile.k)
        throw std::invalid_argument("workspace");
    std::fill(c,c+s.m*s.n,0.f);
    constexpr auto L=T::lanes;
    for(std::size_t j=0;j<s.n;j+=tile.n){
        auto nj=std::min(tile.n,s.n-j);
        for(std::size_t k=0;k<s.k;k+=tile.k){
            auto nk=std::min(tile.k,s.k-k);
            // Blocked transpose: source weight rows contiguous, destination panel p-major.
            for(std::size_t qb=0;qb<nj;qb+=8)
                for(std::size_t pb=0;pb<nk;pb+=8)
                    for(std::size_t q=qb;q<std::min(qb+8,nj);++q)
                        for(std::size_t p=pb;p<std::min(pb+8,nk);++p)
                            scratch[p*nj+q]=w[(j+q)*s.k+k+p];
            std::size_t i=0;
            for(;s.m-i>=4;i+=4){
                std::size_t q=0;
                for(;nj-q>=2*L;q+=2*L)
                    register_tile<T,F,4,2>(a+i*s.k+k,scratch+q,c+i*s.n+j+q,s.k,nj,s.n,nk);
                for(;nj-q>=L;q+=L)
                    register_tile<T,F,4,1>(a+i*s.k+k,scratch+q,c+i*s.n+j+q,s.k,nj,s.n,nk);
                for(;q<nj;++q)
                    for(std::size_t r=0;r<4;++r){
                        auto& dst=c[(i+r)*s.n+j+q];
                        for(std::size_t p=0;p<nk;++p){
                            if constexpr(F)dst=std::fma(a[(i+r)*s.k+k+p],scratch[p*nj+q],dst);
                            else dst+=a[(i+r)*s.k+k+p]*scratch[p*nj+q];
                        }
                    }
            }
            for(;i<s.m;++i){
                std::size_t q=0;
                for(;nj-q>=2*L;q+=2*L)
                    register_tile<T,F,1,2>(a+i*s.k+k,scratch+q,c+i*s.n+j+q,s.k,nj,s.n,nk);
                for(;nj-q>=L;q+=L)
                    register_tile<T,F,1,1>(a+i*s.k+k,scratch+q,c+i*s.n+j+q,s.k,nj,s.n,nk);
                for(;q<nj;++q){
                    auto& dst=c[i*s.n+j+q];
                    for(std::size_t p=0;p<nk;++p){
                        if constexpr(F)dst=std::fma(a[i*s.k+k+p],scratch[p*nj+q],dst);
                        else dst+=a[i*s.k+k+p]*scratch[p*nj+q];
                    }
                }
            }
        }
    }
}
#endif
inline const char* register_isa(bool prefer512){
#if defined(__AVX512F__)
    if(prefer512)return "avx512";
#else
    (void)prefer512;
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
    return "avx2";
#else
    return "scalar";
#endif
}
inline void fp32_register(MatmulShape s,const float* a,const float* w,float* c,
                          MatmulTile tile,float* scratch,std::size_t capacity,bool fused,bool prefer512){
    validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null matrix");
#if defined(__AVX512F__)
    if(prefer512){
        if(fused)register_matmul_impl<Vec512,true>(s,a,w,c,tile,scratch,capacity);
        else register_matmul_impl<Vec512,false>(s,a,w,c,tile,scratch,capacity);
        return;
    }
#else
    (void)prefer512;
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
    if(fused)register_matmul_impl<Vec256,true>(s,a,w,c,tile,scratch,capacity);
    else register_matmul_impl<Vec256,false>(s,a,w,c,tile,scratch,capacity);
#else
    (void)fused;
    fp32_blocked(s,a,w,c,tile,scratch,capacity);
#endif
}
}
