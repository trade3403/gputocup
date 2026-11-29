#pragma once
// Independent C++17 FP32 packed microkernel. A[M,K], W[N,K], C[M,N].
// Caller-owned, disjoint live float arrays; finite inputs; compile -ffp-contract=off -fno-fast-math.
// No runtime ISA dispatch. Full prepack is optional and charged to a separate explicit budget.
#include "fp32_matmul.hpp"
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
namespace cpu_native {
constexpr std::size_t packed_nr=16,packed_kc=128,packed_nc=64,packed_mr=6;
constexpr std::size_t packed_workspace=packed_nc*packed_kc+packed_mr*packed_kc;
inline std::size_t packed_weight_elements(MatmulShape s){
    validate_shape(s);
    if(s.n>std::numeric_limits<std::size_t>::max()-15)throw std::invalid_argument("packed width");
    return checked_elements((s.n+15)/16*16,s.k);
}
// Output layout: contiguous sixteen output channels for each reduction index.
inline void pack_weight_tile(MatmulShape s,const float* w,std::size_t j,std::size_t k,
                             std::size_t nk,float* dst){
    auto valid=std::min(packed_nr,s.n-j);
    for(std::size_t p=0;p<nk;++p){
        for(std::size_t q=0;q<valid;++q)dst[p*16+q]=w[(j+q)*s.k+k+p];
        for(std::size_t q=valid;q<16;++q)dst[p*16+q]=0.f;
    }
}
class PackedWeights {
    std::size_t n_,k_;
    std::vector<float> data_;
public:
    PackedWeights(MatmulShape s,const float* w,std::size_t budget_bytes):n_(s.n),k_(s.k){
        auto count=packed_weight_elements(s);
        if(!w)throw std::invalid_argument("weights");
        if(count>budget_bytes/sizeof(float))throw std::bad_alloc();
        data_.resize(count);
        for(std::size_t j=0;j<s.n;j+=16)pack_weight_tile(s,w,j,0,s.k,data_.data()+j*s.k);
    }
    bool matches(MatmulShape s)const{return n_==s.n&&k_==s.k;}
    std::size_t bytes()const{return data_.size()*sizeof(float);}
    const float* panel(std::size_t j,std::size_t k)const{return data_.data()+j*k_+k*16;}
};
template<std::size_t R>
inline void packed_microkernel(const float* a,const float* b,float* c,std::size_t ldc,std::size_t nk){
#if defined(__AVX2__)
    alignas(32) __m256 lo[R],hi[R];
    for(std::size_t i=0;i<R;++i){lo[i]=_mm256_loadu_ps(c+i*ldc);hi[i]=_mm256_loadu_ps(c+i*ldc+8);}
    // Twelve accumulators for R=6, packed A allows consecutive broadcasts.
    // Unrolling does not reorder any individual output's reduction.
    #pragma GCC unroll 4
    for(std::size_t p=0;p<nk;++p){
        auto b0=_mm256_loadu_ps(b+p*16),b1=_mm256_loadu_ps(b+p*16+8);
        #pragma GCC unroll 6
        for(std::size_t i=0;i<R;++i){
            auto x=_mm256_set1_ps(a[p*R+i]);
            lo[i]=_mm256_add_ps(lo[i],_mm256_mul_ps(x,b0));
            hi[i]=_mm256_add_ps(hi[i],_mm256_mul_ps(x,b1));
        }
    }
    for(std::size_t i=0;i<R;++i){_mm256_storeu_ps(c+i*ldc,lo[i]);_mm256_storeu_ps(c+i*ldc+8,hi[i]);}
#else
    for(std::size_t i=0;i<R;++i)
        for(std::size_t j=0;j<16;++j){
            float sum=c[i*ldc+j];
            for(std::size_t p=0;p<nk;++p)sum+=a[p*R+i]*b[p*16+j];
            c[i*ldc+j]=sum;
        }
#endif
}
template<std::size_t R>
inline void packed_apply(const float* a,const float* b,float* c,std::size_t ldc,std::size_t nk,std::size_t valid){
    if(valid==16){packed_microkernel<R>(a,b,c,ldc,nk);return;}
    alignas(64) float tail[R*16]{};
    for(std::size_t i=0;i<R;++i)std::copy_n(c+i*ldc,valid,tail+i*16);
    packed_microkernel<R>(a,b,tail,16,nk);
    for(std::size_t i=0;i<R;++i)std::copy_n(tail+i*16,valid,c+i*ldc);
}
template<std::size_t R>
inline void packed_rows(MatmulShape s,const float* a,const float* wpanel,const PackedWeights* weights,
                        float* c,float* ap,std::size_t i,std::size_t j,std::size_t k,std::size_t nj,std::size_t nk){
    for(std::size_t p=0;p<nk;++p)
        for(std::size_t r=0;r<R;++r)ap[p*R+r]=a[(i+r)*s.k+k+p];
    for(std::size_t q=0;q<nj;q+=16){
        auto b=weights?weights->panel(j+q,k):wpanel+q*nk;
        packed_apply<R>(ap,b,c+i*s.n+j+q,s.n,nk,std::min<std::size_t>(16,nj-q));
    }
}
inline void fp32_packed(MatmulShape s,const float* a,const float* w,float* c,
                        float* scratch,std::size_t capacity,const PackedWeights* weights=nullptr){
    validate_shape(s);
    if(!a||!c||(!weights&&!w)||!scratch||capacity<packed_workspace||
       (weights&&!weights->matches(s)))throw std::invalid_argument("packed arguments");
    auto ap=scratch+packed_nc*packed_kc;
    std::fill(c,c+s.m*s.n,0.f);
    for(std::size_t j=0;j<s.n;j+=packed_nc){
        auto nj=std::min(packed_nc,s.n-j);
        for(std::size_t k=0;k<s.k;k+=packed_kc){
            auto nk=std::min(packed_kc,s.k-k);
            if(!weights)
                for(std::size_t q=0;q<nj;q+=16)pack_weight_tile(s,w,j+q,k,nk,scratch+q*nk);
            std::size_t i=0;
            for(;s.m-i>=6;i+=6)packed_rows<6>(s,a,scratch,weights,c,ap,i,j,k,nj,nk);
            if(s.m-i>=4){packed_rows<4>(s,a,scratch,weights,c,ap,i,j,k,nj,nk);i+=4;}
            if(s.m-i>=2){packed_rows<2>(s,a,scratch,weights,c,ap,i,j,k,nj,nk);i+=2;}
            if(i<s.m)packed_rows<1>(s,a,scratch,weights,c,ap,i,j,k,nj,nk);
        }
    }
}
}
