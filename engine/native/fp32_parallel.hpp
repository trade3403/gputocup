#pragma once
#include "fp32_fused_decode.hpp"
#ifdef GPUCPU_RUNTIME_SIMD
#include "fp32_packed16_runtime.hpp"
#endif
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace cpu_native {
// Persistent workers; partition disjoint output channels, never split K.
// The caller owns all arrays until run() returns. One in-flight operation per pool.
class StrictFp32Pool {
    struct Task { MatmulShape s{}; const float* a=nullptr; const float* w=nullptr; float* c=nullptr; bool packed=false; };
    size_t count_;
    std::vector<std::thread> workers_;
    std::mutex submit_, state_;
    std::condition_variable ready_, finished_;
    Task task_;
    size_t generation_=0, pending_=0;
    bool stop_=false;
    std::exception_ptr error_;
    static void compute(const Task& t,size_t worker,size_t participants) {
        auto s=t.s;
        // Multiples of 16 preserve the existing vector grouping and avoid sharing
        // most cache lines. One worker owns every accumulation for each output.
        const size_t blocks=s.n/16+(s.n%16!=0);
        const size_t q=blocks/participants, r=blocks%participants;
        const size_t first=worker*q+std::min(worker,r);
        const size_t last=first+q+(worker<r);
        if(first==last)return;
        const size_t begin=first*16, end=last==blocks?s.n:last*16;
#ifdef GPUCPU_RUNTIME_SIMD
        if(t.packed){strict_packed16_slice(s,t.a,t.w,t.c,begin,end);return;}
        if(runtime_isa()!=RuntimeIsa::legacy){runtime_strict_slice(s,t.a,t.w,t.c,begin,end);return;}
#endif
        for(size_t row=0;row<s.m;++row) {
            MatmulShape slice{1,end-begin,s.k};
            if(s.m==1)strict_decode_fused(slice,t.a,t.w+begin*s.k,t.c+begin);
            else strict_small(slice,t.a+row*s.k,t.w+begin*s.k,t.c+row*s.n+begin);
        }
    }
    void worker(size_t id) noexcept {
        size_t seen=0;
        for(;;){
            Task t;
            {
                std::unique_lock<std::mutex> lock(state_);
                ready_.wait(lock,[&]{return stop_||generation_!=seen;});
                if(stop_)return;
                seen=generation_;t=task_;
            }
            std::exception_ptr e;
            try{compute(t,id,count_);}catch(...){e=std::current_exception();}
            {
                std::lock_guard<std::mutex> lock(state_);
                if(e&&!error_)error_=e;
                if(--pending_==0)finished_.notify_one();
            }
        }
    }
    void shutdown() noexcept {
        {std::lock_guard<std::mutex> lock(state_);stop_=true;}
        ready_.notify_all();
        for(auto& w:workers_)if(w.joinable())w.join();
    }
public:
    explicit StrictFp32Pool(size_t count):count_(count){
        if(!count||count>64)throw std::invalid_argument("FP32 thread count must be 1..64");
        try{workers_.reserve(count-1);for(size_t i=1;i<count;++i)workers_.emplace_back([this,i]{worker(i);});}
        catch(...){shutdown();throw;}
    }
    ~StrictFp32Pool(){shutdown();}
    StrictFp32Pool(const StrictFp32Pool&)=delete;
    StrictFp32Pool& operator=(const StrictFp32Pool&)=delete;
    size_t threads() const noexcept{return count_;}
    void run(MatmulShape s,const float* a,const float* w,float* c,bool packed=false){
        validate_shape(s);if(!a||!w||!c)throw std::invalid_argument("null");
#ifdef GPUCPU_RUNTIME_SIMD
        if(packed&&(s.n%16||runtime_isa()==RuntimeIsa::legacy))throw std::invalid_argument("packed16 requires SSE2 or AVX and N divisible by 16");
#else
        if(packed)throw std::invalid_argument("packed16 not compiled");
#endif
        std::lock_guard<std::mutex> submit(submit_);
        // Avoid dispatching tiny projections. Multiplication s.n*s.k is validated.
        if(count_==1||s.n<32||s.n*s.k<262144/s.m){
#ifdef GPUCPU_RUNTIME_SIMD
            if(packed){strict_packed16_slice(s,a,w,c,0,s.n);return;}
            if(runtime_isa()!=RuntimeIsa::legacy){runtime_strict_slice(s,a,w,c,0,s.n);return;}
#endif
            strict_decode_fused(s,a,w,c);return;
        }
        Task t{s,a,w,c,packed};
        {
            std::lock_guard<std::mutex> lock(state_);
            task_=t;error_=nullptr;pending_=count_-1;++generation_;
        }
        ready_.notify_all();
        std::exception_ptr local;
        try{compute(t,0,count_);}catch(...){local=std::current_exception();}
        std::unique_lock<std::mutex> lock(state_);
        finished_.wait(lock,[&]{return pending_==0;});
        if(local)std::rethrow_exception(local);
        if(error_)std::rethrow_exception(error_);
    }
};
inline size_t configured_fp32_threads(){
    const char* p=std::getenv("GPUCPU_FP32_THREADS");
    if(!p)return 1;
    size_t n=0;
    if(!*p)throw std::invalid_argument("empty GPUCPU_FP32_THREADS");
    for(;*p;++p){
        if(*p<'0'||*p>'9'||n>64)throw std::invalid_argument("GPUCPU_FP32_THREADS");
        n=n*10+size_t(*p-'0');
    }
    if(!n||n>64)throw std::invalid_argument("GPUCPU_FP32_THREADS");
    return n;
}
inline StrictFp32Pool& native_fp32_pool(){
    static StrictFp32Pool pool(configured_fp32_threads());
    return pool;
}
inline void parallel_strict_fp32(MatmulShape s,const float* a,const float* w,float* c){
    native_fp32_pool().run(s,a,w,c);
}
}
