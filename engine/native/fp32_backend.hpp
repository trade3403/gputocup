#pragma once
#include "fp32_fused_decode.hpp"
#include <cblas.h>
#include <climits>
namespace cpu_native {
enum class Backend { openblas, strict };
// Configure once before starting worker threads; OpenBLAS thread count is process-wide.
inline void configure_blas_threads(int threads){
 if(threads<1)throw std::invalid_argument("threads");
 openblas_set_num_threads(threads);
}
// Caller owns disjoint buffers. No explicit weight copies or scratch allocations.
inline void backend_matmul(MatmulShape s,const float* a,const float* w,float* c,Backend backend){
 validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null");
 if(backend==Backend::strict){strict_decode_fused(s,a,w,c);return;}
 if(s.m>INT_MAX||s.n>INT_MAX||s.k>INT_MAX)throw std::invalid_argument("BLAS dimension overflow");
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(s.m),int(s.n),int(s.k),1.f,a,int(s.k),w,int(s.k),0.f,c,int(s.n));
}
}
