#pragma once
#include "fp32_isa_study.hpp"
#include <chrono>
namespace cpu_native {
#if defined(__AVX2__) && defined(__FMA__)
template<bool F> void asm6(const float*,const float*,float*,std::size_t,std::size_t);
template<> __attribute__((noinline)) inline void asm6<false>(const float* a,const float* b,float* c,std::size_t ldc,std::size_t k){
 auto stride=ldc*sizeof(float); auto count=k;
 asm volatile(
 "mov %[c], %%r8\n\t"
 "vmovups (%%r8), %%ymm4\n\tvmovups 32(%%r8), %%ymm5\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm6\n\tvmovups 32(%%r8), %%ymm7\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm8\n\tvmovups 32(%%r8), %%ymm9\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm10\n\tvmovups 32(%%r8), %%ymm11\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm12\n\tvmovups 32(%%r8), %%ymm13\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm14\n\tvmovups 32(%%r8), %%ymm15\n\tadd %[stride], %%r8\n\t"
 "1:\n\tvmovups (%[b]), %%ymm0\n\tvmovups 32(%[b]), %%ymm1\n\t"
 "vbroadcastss 0(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm4, %%ymm4\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm5, %%ymm5\n\t"
"vbroadcastss 4(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm6, %%ymm6\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm7, %%ymm7\n\t"
"vbroadcastss 8(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm8, %%ymm8\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm9, %%ymm9\n\t"
"vbroadcastss 12(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm10, %%ymm10\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm11, %%ymm11\n\t"
"vbroadcastss 16(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm12, %%ymm12\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm13, %%ymm13\n\t"
"vbroadcastss 20(%[a]), %%ymm2\n\tvmulps %%ymm0, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm14, %%ymm14\n\tvmulps %%ymm1, %%ymm2, %%ymm3\n\tvaddps %%ymm3, %%ymm15, %%ymm15\n\t"
 "add $24, %[a]\n\tadd $64, %[b]\n\tdec %[count]\n\tjnz 1b\n\tmov %[c], %%r8\n\t"
 "vmovups %%ymm4, (%%r8)\n\tvmovups %%ymm5, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm6, (%%r8)\n\tvmovups %%ymm7, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm8, (%%r8)\n\tvmovups %%ymm9, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm10, (%%r8)\n\tvmovups %%ymm11, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm12, (%%r8)\n\tvmovups %%ymm13, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm14, (%%r8)\n\tvmovups %%ymm15, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
 : [a] "+&r"(a),[b] "+&r"(b),[count] "+&r"(count)
 : [c] "r"(c),[stride] "r"(stride)
 : "r8","cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
}
template<> __attribute__((noinline)) inline void asm6<true>(const float* a,const float* b,float* c,std::size_t ldc,std::size_t k){
 auto stride=ldc*sizeof(float); auto count=k;
 asm volatile(
 "mov %[c], %%r8\n\t"
 "vmovups (%%r8), %%ymm4\n\tvmovups 32(%%r8), %%ymm5\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm6\n\tvmovups 32(%%r8), %%ymm7\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm8\n\tvmovups 32(%%r8), %%ymm9\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm10\n\tvmovups 32(%%r8), %%ymm11\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm12\n\tvmovups 32(%%r8), %%ymm13\n\tadd %[stride], %%r8\n\t"
"vmovups (%%r8), %%ymm14\n\tvmovups 32(%%r8), %%ymm15\n\tadd %[stride], %%r8\n\t"
 "1:\n\tvmovups (%[b]), %%ymm0\n\tvmovups 32(%[b]), %%ymm1\n\t"
 "vbroadcastss 0(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm4\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm5\n\t"
"vbroadcastss 4(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm6\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm7\n\t"
"vbroadcastss 8(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm8\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm9\n\t"
"vbroadcastss 12(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm10\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm11\n\t"
"vbroadcastss 16(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm12\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm13\n\t"
"vbroadcastss 20(%[a]), %%ymm2\n\tvfmadd231ps %%ymm0, %%ymm2, %%ymm14\n\tvfmadd231ps %%ymm1, %%ymm2, %%ymm15\n\t"
 "add $24, %[a]\n\tadd $64, %[b]\n\tdec %[count]\n\tjnz 1b\n\tmov %[c], %%r8\n\t"
 "vmovups %%ymm4, (%%r8)\n\tvmovups %%ymm5, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm6, (%%r8)\n\tvmovups %%ymm7, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm8, (%%r8)\n\tvmovups %%ymm9, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm10, (%%r8)\n\tvmovups %%ymm11, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm12, (%%r8)\n\tvmovups %%ymm13, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
"vmovups %%ymm14, (%%r8)\n\tvmovups %%ymm15, 32(%%r8)\n\tadd %[stride], %%r8\n\t"
 : [a] "+&r"(a),[b] "+&r"(b),[count] "+&r"(count)
 : [c] "r"(c),[stride] "r"(stride)
 : "r8","cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
}
struct KernelTimes { double packing=0,compute=0; };
template<bool F,bool Assembly,bool Profile=false>
void isolated(MatmulShape s,const float* a,const float* w,float* c,float* scratch,std::size_t capacity,KernelTimes& times){
 validate_shape(s);if(!a||!w||!c||!scratch||capacity<packed_workspace)throw std::invalid_argument("workspace");
 using Clock=std::chrono::steady_clock;
 auto measure=[&](auto fn,double& t){if constexpr(Profile){auto start=Clock::now();fn();t+=std::chrono::duration<double>(Clock::now()-start).count();}else fn();};
 std::fill(c,c+s.m*s.n,0.f);
 for(std::size_t j=0;j<s.n;j+=packed_nc){auto nj=std::min(packed_nc,s.n-j);
 for(std::size_t k=0;k<s.k;k+=packed_kc){auto nk=std::min(packed_kc,s.k-k);
 measure([&]{for(std::size_t q=0;q<nj;q+=16)pack_weight_tile(s,w,j+q,k,nk,scratch+q*nk);},times.packing);
 std::size_t i=0;auto ap=scratch+packed_nc*packed_kc;
 for(;s.m-i>=6;i+=6){
 measure([&]{for(std::size_t p=0;p<nk;++p)for(std::size_t r=0;r<6;++r)ap[p*6+r]=a[(i+r)*s.k+k+p];},times.packing);
 measure([&]{for(std::size_t q=0;q<nj;q+=16){auto valid=std::min<std::size_t>(16,nj-q);auto out=c+i*s.n+j+q;auto b=scratch+q*nk;
 auto run=[&](float* dst,std::size_t ld){if constexpr(Assembly)asm6<F>(ap,b,dst,ld,nk);else isa_kernel<Vec256,F,6>(ap,b,dst,ld,nk);};
 if(valid==16)run(out,s.n);else{alignas(32) float tail[96]{};for(std::size_t r=0;r<6;++r)std::copy_n(out+r*s.n,valid,tail+r*16);run(tail,16);for(std::size_t r=0;r<6;++r)std::copy_n(tail+r*16,valid,out+r*s.n);}
 }},times.compute);}
 // Residual rows use existing kernel; profiling groups packing and compute together here.
 measure([&]{if(s.m-i>=4){isa_rows<Vec256,F,4>(s,a,c,scratch,i,j,k,nj,nk);i+=4;}if(s.m-i>=2){isa_rows<Vec256,F,2>(s,a,c,scratch,i,j,k,nj,nk);i+=2;}if(i<s.m)isa_rows<Vec256,F,1>(s,a,c,scratch,i,j,k,nj,nk);},times.compute);
 }}
}
#endif
}
