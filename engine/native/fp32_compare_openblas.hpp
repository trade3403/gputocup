#pragma once
// Optional model-comparison adapter. Use the official CBLAS declarations.
// Windows resolves only a DLL packaged next to this standalone executable;
// Linux uses the existing system OpenBLAS. No changes to the production worker.
#include "fp32_matmul.hpp"
#include <cblas.h>
#include <climits>
#include <iostream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#endif
namespace cpu_native {
class ComparisonBlas {
#ifdef _WIN32
    HMODULE lib_;
    template<class T> T sym(const char* name){
        auto p=GetProcAddress(lib_,name);
        if(!p)throw std::runtime_error(std::string("OpenBLAS symbol missing: ")+name);
        return reinterpret_cast<T>(p);
    }
    static HMODULE open(){
        wchar_t buf[32768];
        DWORD n=GetModuleFileNameW(nullptr,buf,DWORD(sizeof(buf)/sizeof(buf[0])));
        if(!n||n>=sizeof(buf)/sizeof(buf[0]))throw std::runtime_error("executable path");
        auto p=std::filesystem::path(buf).parent_path()/L"blas"/L"libopenblas.dll";
        auto h=LoadLibraryExW(p.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)throw std::runtime_error("OpenBLAS DLL load failed: "+std::to_string(GetLastError()));
        return h;
    }
#endif
public:
    decltype(&cblas_sgemm) gemm;
    decltype(&cblas_sgemv) gemv;
    decltype(&openblas_set_num_threads) set_threads;
    decltype(&openblas_get_num_threads) get_threads;
    decltype(&openblas_get_config) config;
    decltype(&openblas_get_corename) core;
#ifdef _WIN32
    ComparisonBlas():lib_(open()),gemm(sym<decltype(gemm)>("cblas_sgemm")),gemv(sym<decltype(gemv)>("cblas_sgemv")),
        set_threads(sym<decltype(set_threads)>("openblas_set_num_threads")),get_threads(sym<decltype(get_threads)>("openblas_get_num_threads")),
        config(sym<decltype(config)>("openblas_get_config")),core(sym<decltype(core)>("openblas_get_corename")){}
#else
    ComparisonBlas():gemm(&cblas_sgemm),gemv(&cblas_sgemv),set_threads(&openblas_set_num_threads),
        get_threads(&openblas_get_num_threads),config(&openblas_get_config),core(&openblas_get_corename){}
#endif
    // Module remains loaded for process lifetime, including BLAS worker shutdown.
    void configure(int n){
        set_threads(n);
        if(get_threads()!=n)throw std::runtime_error("OpenBLAS thread count mismatch");
        std::cout<<"V84_BLAS_THREADS="<<get_threads()<<" CORE="<<core()<<" CONFIG="<<config()<<std::endl;
    }
    void matmul(MatmulShape s,const float* a,const float* w,float* c){
        validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null");
        if(s.m>INT_MAX||s.n>INT_MAX||s.k>INT_MAX)throw std::invalid_argument("BLAS dimension overflow");
        if(s.m==1)gemv(CblasRowMajor,CblasNoTrans,int(s.n),int(s.k),1.f,w,int(s.k),a,1,0.f,c,1);
        else gemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(s.m),int(s.n),int(s.k),1.f,a,int(s.k),w,int(s.k),0.f,c,int(s.n));
    }
};
inline ComparisonBlas& comparison_blas(){static ComparisonBlas api;return api;}
}
