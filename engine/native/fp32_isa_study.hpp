#pragma once
// Identical packing and tiling for the controlled ISA/FMA factorial experiment.
// No global fast math; strict modes keep ascending K and separate rounding.
#include "fp32_packed.hpp"
#include "fp32_register.hpp"
namespace cpu_native {
#if defined(__AVX2__) || defined(__AVX512F__)
template<class T,bool F,std::size_t R>
__attribute__((noinline)) void isa_kernel(const float* a,const float* b,float* c,std::size_t ldc,std::size_t nk){
    constexpr std::size_t B=16/T::lanes;
    alignas(64) typename T::V acc[R][B];
    for(std::size_t i=0;i<R;++i)
        for(std::size_t q=0;q<B;++q)acc[i][q]=T::load(c+i*ldc+q*T::lanes);
    #pragma GCC unroll 4
    for(std::size_t p=0;p<nk;++p){
        alignas(64) typename T::V bv[B];
        for(std::size_t q=0;q<B;++q)bv[q]=T::load(b+p*16+q*T::lanes);
        #pragma GCC unroll 6
        for(std::size_t i=0;i<R;++i){
            auto av=T::splat(a[p*R+i]);
            for(std::size_t q=0;q<B;++q)acc[i][q]=T::template madd<F>(acc[i][q],av,bv[q]);
        }
    }
    for(std::size_t i=0;i<R;++i)
        for(std::size_t q=0;q<B;++q)T::store(c+i*ldc+q*T::lanes,acc[i][q]);
}
template<class T,bool F,std::size_t R>
void isa_rows(MatmulShape s,const float* a,float* c,float* scratch,std::size_t i,
              std::size_t j,std::size_t k,std::size_t nj,std::size_t nk){
    auto ap=scratch+packed_nc*packed_kc;
    for(std::size_t p=0;p<nk;++p)
        for(std::size_t r=0;r<R;++r)ap[p*R+r]=a[(i+r)*s.k+k+p];
    for(std::size_t q=0;q<nj;q+=16){
        const auto* b=scratch+q*nk;
        auto* out=c+i*s.n+j+q;
        auto valid=std::min<std::size_t>(16,nj-q);
        if(valid==16)isa_kernel<T,F,R>(ap,b,out,s.n,nk);
        else{
            alignas(64) float tail[R*16]{};
            for(std::size_t row=0;row<R;++row)std::copy_n(out+row*s.n,valid,tail+row*16);
            isa_kernel<T,F,R>(ap,b,tail,16,nk);
            for(std::size_t row=0;row<R;++row)std::copy_n(tail+row*16,valid,out+row*s.n);
        }
    }
}
template<class T,bool F>
void isa_matmul(MatmulShape s,const float* a,const float* w,float* c,float* scratch){
    std::fill(c,c+s.m*s.n,0.f);
    for(std::size_t j=0;j<s.n;j+=packed_nc){
        auto nj=std::min(packed_nc,s.n-j);
        for(std::size_t k=0;k<s.k;k+=packed_kc){
            auto nk=std::min(packed_kc,s.k-k);
            for(std::size_t q=0;q<nj;q+=16)pack_weight_tile(s,w,j+q,k,nk,scratch+q*nk);
            std::size_t i=0;
            for(;s.m-i>=6;i+=6)isa_rows<T,F,6>(s,a,c,scratch,i,j,k,nj,nk);
            if(s.m-i>=4){isa_rows<T,F,4>(s,a,c,scratch,i,j,k,nj,nk);i+=4;}
            if(s.m-i>=2){isa_rows<T,F,2>(s,a,c,scratch,i,j,k,nj,nk);i+=2;}
            if(i<s.m)isa_rows<T,F,1>(s,a,c,scratch,i,j,k,nj,nk);
        }
    }
}
#endif
inline bool isa_available(bool wide,bool fused){
#if !defined(__FMA__)
    if(fused)return false;
#else
    (void)fused;
#endif
#if defined(__AVX512F__)
    if(wide)return true;
#else
    if(wide)return false;
#endif
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}
inline void fp32_isa_study(MatmulShape s,const float* a,const float* w,float* c,float* scratch,
                           std::size_t capacity,bool wide,bool fused){
    validate_shape(s);
    if(!a||!w||!c||!scratch||capacity<packed_workspace)throw std::invalid_argument("workspace");
    if(!isa_available(wide,fused))throw std::invalid_argument("requested ISA unavailable in build");
#if defined(__AVX512F__)
    if(wide){
        if(fused)isa_matmul<Vec512,true>(s,a,w,c,scratch);
        else isa_matmul<Vec512,false>(s,a,w,c,scratch);
        return;
    }
#endif
#if defined(__AVX2__)
    if(fused)isa_matmul<Vec256,true>(s,a,w,c,scratch);
    else isa_matmul<Vec256,false>(s,a,w,c,scratch);
#endif
}
}
