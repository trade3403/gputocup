#pragma once
#include "fp32_packed.hpp"
namespace cpu_native {
// Cache a single K slab of A across all N panels; no persistent weight copy.
inline size_t reuse_workspace(MatmulShape s){validate_shape(s);auto a=checked_elements(s.m,std::min(s.k,packed_kc));if(a>std::numeric_limits<size_t>::max()-packed_nc*packed_kc)throw std::invalid_argument("workspace overflow");return a+packed_nc*packed_kc;}
template<size_t R> void reuse_pack(MatmulShape s,const float* a,float* ap,size_t i,size_t k,size_t nk){
 for(size_t p=0;p<nk;++p)for(size_t r=0;r<R;++r)ap[i*nk+p*R+r]=a[(i+r)*s.k+k+p];
}
template<size_t R> void reuse_apply(MatmulShape s,const float* ap,const float* bp,float* c,size_t i,size_t j,size_t nj,size_t nk){
 for(size_t q=0;q<nj;q+=16)packed_apply<R>(ap+i*nk,bp+q*nk,c+i*s.n+j+q,s.n,nk,std::min<size_t>(16,nj-q));
}
inline bool fp32_reuse(MatmulShape s,const float* a,const float* w,float* c,float* scratch,size_t cap){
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
 for(size_t q=0;q<nj;q+=16)pack_weight_tile(s,w,j+q,k,nk,scratch+q*nk);
 i=0;for(;s.m-i>=6;i+=6)reuse_apply<6>(s,ap,scratch,c,i,j,nj,nk);
 if(s.m-i>=4){reuse_apply<4>(s,ap,scratch,c,i,j,nj,nk);i+=4;}
 if(s.m-i>=2){reuse_apply<2>(s,ap,scratch,c,i,j,nj,nk);i+=2;}
 if(i<s.m)reuse_apply<1>(s,ap,scratch,c,i,j,nj,nk);
 }}
 return true;
}
}
