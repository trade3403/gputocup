#pragma once
#include "fp32_transpose_pack.hpp"
namespace cpu_native {
// Strict decode: transpose eight weight rows in registers, consume immediately.
// No packed memory and no horizontal reduction; each lane follows increasing K.
inline void strict_decode_fused(MatmulShape s,const float* a,const float* w,float* c){
 validate_shape(s); if(!a||!w||!c)throw std::invalid_argument("null");
 if(s.m!=1){strict_small(s,a,w,c);return;}
 size_t j=0;
#if defined(__AVX2__)
 for(;s.n-j>=8;j+=8){
  __m256 acc=_mm256_setzero_ps(); size_t p=0;
  for(;s.k-p>=8;p+=8){
   __m256 x[8],t[8],u[8];
   for(size_t i=0;i<8;++i)x[i]=_mm256_loadu_ps(w+(j+i)*s.k+p);
   for(size_t i=0;i<8;i+=2){t[i]=_mm256_unpacklo_ps(x[i],x[i+1]);t[i+1]=_mm256_unpackhi_ps(x[i],x[i+1]);}
   for(size_t i=0;i<8;i+=4){u[i]=_mm256_shuffle_ps(t[i],t[i+2],0x44);u[i+1]=_mm256_shuffle_ps(t[i],t[i+2],0xee);u[i+2]=_mm256_shuffle_ps(t[i+1],t[i+3],0x44);u[i+3]=_mm256_shuffle_ps(t[i+1],t[i+3],0xee);}
   for(size_t i=0;i<4;++i)acc=_mm256_add_ps(acc,_mm256_mul_ps(_mm256_set1_ps(a[p+i]),_mm256_permute2f128_ps(u[i],u[i+4],0x20)));
   for(size_t i=0;i<4;++i)acc=_mm256_add_ps(acc,_mm256_mul_ps(_mm256_set1_ps(a[p+i+4]),_mm256_permute2f128_ps(u[i],u[i+4],0x31)));
  }
  for(;p<s.k;++p){__m256 v=_mm256_setr_ps(w[j*s.k+p],w[(j+1)*s.k+p],w[(j+2)*s.k+p],w[(j+3)*s.k+p],w[(j+4)*s.k+p],w[(j+5)*s.k+p],w[(j+6)*s.k+p],w[(j+7)*s.k+p]);acc=_mm256_add_ps(acc,_mm256_mul_ps(_mm256_set1_ps(a[p]),v));}
  _mm256_storeu_ps(c+j,acc);
 }
#endif
 for(;j<s.n;++j){float v=0;for(size_t p=0;p<s.k;++p)v+=a[p]*w[j*s.k+p];c[j]=v;}
}
}
