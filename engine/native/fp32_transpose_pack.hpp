#pragma once
#include "fp32_panel_reuse.hpp"
namespace cpu_native {
inline void transpose_pack(MatmulShape s,const float* w,size_t j,size_t k,size_t nk,float* dst){
#if defined(__AVX2__)
 if(s.n-j>=16){
 size_t p=0;
 for(;nk-p>=8;p+=8)for(size_t q=0;q<16;q+=8){
 __m256 x[8],t[8],u[8];
 for(size_t i=0;i<8;++i)x[i]=_mm256_loadu_ps(w+(j+q+i)*s.k+k+p);
 for(size_t i=0;i<8;i+=2){t[i]=_mm256_unpacklo_ps(x[i],x[i+1]);t[i+1]=_mm256_unpackhi_ps(x[i],x[i+1]);}
 for(size_t i=0;i<8;i+=4){u[i]=_mm256_shuffle_ps(t[i],t[i+2],0x44);u[i+1]=_mm256_shuffle_ps(t[i],t[i+2],0xee);u[i+2]=_mm256_shuffle_ps(t[i+1],t[i+3],0x44);u[i+3]=_mm256_shuffle_ps(t[i+1],t[i+3],0xee);}
 for(size_t i=0;i<4;++i){_mm256_storeu_ps(dst+(p+i)*16+q,_mm256_permute2f128_ps(u[i],u[i+4],0x20));_mm256_storeu_ps(dst+(p+i+4)*16+q,_mm256_permute2f128_ps(u[i],u[i+4],0x31));}
 }
 for(;p<nk;++p)for(size_t q=0;q<16;++q)dst[p*16+q]=w[(j+q)*s.k+k+p];
 return;
 }
#endif
 pack_weight_tile(s,w,j,k,nk,dst);
}
// Vectorize across independent output dots, not reduction order.
inline void strict_small(MatmulShape s,const float* a,const float* w,float* c){
 validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null");
 for(size_t i=0;i<s.m;++i){
 size_t j=0;
#if defined(__AVX2__)
 for(;s.n-j>=4;j+=4){
 float v[4]={};
 for(size_t p=0;p<s.k;++p){float x=a[i*s.k+p];for(size_t q=0;q<4;++q)v[q]+=x*w[(j+q)*s.k+p];}
 std::copy_n(v,4,c+i*s.n+j);
 }
#endif
 for(;j<s.n;++j){float v=0;for(size_t p=0;p<s.k;++p)v+=a[i*s.k+p]*w[j*s.k+p];c[i*s.n+j]=v;}
 }
}
inline bool fp32_transpose_reuse(MatmulShape s,const float* a,const float* w,float* c,float* scratch,size_t cap){
 validate_shape(s);if(!a||!w||!c||!scratch)throw std::invalid_argument("null");
 if(cap<reuse_workspace(s)){fp32_packed(s,a,w,c,scratch,cap);return false;}
 auto ap=scratch+packed_nc*packed_kc;
 std::fill(c,c+s.m*s.n,0.f);
 for(size_t k=0;k<s.k;k+=packed_kc){auto nk=std::min(packed_kc,s.k-k);
 size_t i=0;
 for(;s.m-i>=6;i+=6)reuse_pack<6>(s,a,ap,i,k,nk);
 if(s.m-i>=4){reuse_pack<4>(s,a,ap,i,k,nk);i+=4;}
 if(s.m-i>=2){reuse_pack<2>(s,a,ap,i,k,nk);i+=2;}
 if(i<s.m)reuse_pack<1>(s,a,ap,i,k,nk);
 for(size_t j=0;j<s.n;j+=packed_nc){auto nj=std::min(packed_nc,s.n-j);
 for(size_t q=0;q<nj;q+=16)transpose_pack(s,w,j+q,k,nk,scratch+q*nk);
 i=0;for(;s.m-i>=6;i+=6)reuse_apply<6>(s,ap,scratch,c,i,j,nj,nk);
 if(s.m-i>=4){reuse_apply<4>(s,ap,scratch,c,i,j,nj,nk);i+=4;}
 if(s.m-i>=2){reuse_apply<2>(s,ap,scratch,c,i,j,nj,nk);i+=2;}
 if(i<s.m)reuse_apply<1>(s,ap,scratch,c,i,j,nj,nk);
 }}
 return true;
}
}
