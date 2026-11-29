#pragma once
// Row-major A[M,K], pretransposed weights W[N,K], C[M,N], all FP32.
// Inputs/output/scratch must be disjoint, correctly sized, live float arrays.
// Compile without fast-math or contraction for sequential accumulation parity.
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace cpu_native {
struct MatmulShape {std::size_t m,n,k;};
struct MatmulTile {std::size_t n,k;bool direct=false;};
inline std::size_t checked_elements(std::size_t a,std::size_t b){
    if(!a||!b||a>std::numeric_limits<std::size_t>::max()/sizeof(float)/b)
        throw std::invalid_argument("matrix dimensions");
    return a*b;
}
inline void validate_shape(MatmulShape s){
    checked_elements(s.m,s.k);checked_elements(s.n,s.k);checked_elements(s.m,s.n);
}
inline MatmulTile select_tile(MatmulShape s,std::size_t cache_bytes,std::size_t scratch_elements){
    validate_shape(s);
    if(s.m<=2||scratch_elements==0)return {0,0,true};
    MatmulTile best{0,0,true};std::size_t score=0;
    // Approximate working set of one packed panel, four input rows and four output rows.
    // This heuristic is not a measured optimal cache occupancy.
    for(std::size_t nc:{16u,32u,64u,128u})
        for(std::size_t kc:{16u,32u,64u,128u,256u}){
            auto n=std::min(nc,s.n),k=std::min(kc,s.k);
            if(n*k>scratch_elements||sizeof(float)*(n*k+4*(n+k))>cache_bytes)continue;
            if(n*k>score){score=n*k;best={n,k,false};}
        }
    return best;
}
inline void fp32_direct(MatmulShape s,const float* a,const float* w,float* c){
    validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null matrix");
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            float sum=0;
            for(std::size_t k=0;k<s.k;++k)sum+=a[i*s.k+k]*w[j*s.k+k];
            c[i*s.n+j]=sum;
        }
}
inline void fp32_blocked(MatmulShape s,const float* a,const float* w,float* c,
                         MatmulTile tile,float* scratch,std::size_t scratch_elements){
    validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null matrix");
    if(tile.direct){fp32_direct(s,a,w,c);return;}
    if(!scratch||!tile.n||!tile.k||tile.n>s.n||tile.k>s.k||
       tile.n>scratch_elements/tile.k)throw std::invalid_argument("workspace");
    std::fill(c,c+s.m*s.n,0.0f);
    for(std::size_t j=0;j<s.n;j+=tile.n){
        auto nj=std::min(tile.n,s.n-j);
        for(std::size_t k=0;k<s.k;k+=tile.k){
            auto nk=std::min(tile.k,s.k-k);
            for(std::size_t p=0;p<nk;++p)
                for(std::size_t q=0;q<nj;++q)scratch[p*nj+q]=w[(j+q)*s.k+k+p];
            // Reuse packed weights across rows, vectorize independent output columns.
            // Each output still visits the reduction dimension in ascending order.
            std::size_t i=0;
            for(;s.m-i>=4;i+=4){
                float* c0=c+i*s.n+j;float* c1=c0+s.n;
                float* c2=c1+s.n;float* c3=c2+s.n;
                for(std::size_t p=0;p<nk;++p){
                    const float* b=scratch+p*nj;
                    const float a0=a[i*s.k+k+p],a1=a[(i+1)*s.k+k+p];
                    const float a2=a[(i+2)*s.k+k+p],a3=a[(i+3)*s.k+k+p];
                    for(std::size_t q=0;q<nj;++q){
                        c0[q]+=a0*b[q];c1[q]+=a1*b[q];c2[q]+=a2*b[q];c3[q]+=a3*b[q];
                    }
                }
            }
            for(;i<s.m;++i)
                for(std::size_t p=0;p<nk;++p){
                    auto v=a[i*s.k+k+p];const float* b=scratch+p*nj;
                    float* dst=c+i*s.n+j;
                    for(std::size_t q=0;q<nj;++q)dst[q]+=v*b[q];
                }
        }
    }
}
}
