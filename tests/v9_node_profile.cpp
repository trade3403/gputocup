// Physical calibration; not a production worker or model throughput benchmark.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "../engine/native/fp32_parallel.hpp"
#include "../engine/native/fp32_compare_openblas.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>
using namespace cpu_native;
using Clock=std::chrono::steady_clock;
using V=std::vector<float>;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
struct Matrix {
    std::string name;
    size_t n,k;
    V row,packed;
    Matrix(const char* file,const char* label,size_t n_,size_t k_):name(label),n(n_),k(k_),row(checked_elements(n,k)){
        std::ifstream f(std::string("weights/")+file,std::ios::binary);
        if(!f.read(reinterpret_cast<char*>(row.data()),std::streamsize(row.size()*sizeof(float)))||f.peek()!=EOF)throw std::runtime_error("weight file "+name);
        packed=row;pack16_inplace(packed,n,k);
    }
};
struct Projection {
    const Matrix* w;
    MatmulShape s;
    V input,ref,out;
    Projection(const Matrix& m,size_t rows):w(&m),s{rows,m.n,m.k},input(rows*m.k),ref(rows*m.n),out(rows*m.n){
        for(size_t i=0;i<input.size();++i)input[i]=float(int((i*17+13)%257)-128)/4096.f;
        fp32_direct(s,input.data(),m.row.data(),ref.data());
    }
};
struct Choice {std::string mode;size_t threads=0;double sec=1e100;};
void run_phase(std::vector<Projection>& ops,size_t n,const std::string& mode,Choice& best){
    std::vector<double> totals;std::vector<std::vector<double>> times(ops.size());double maxerr=0;
    auto measure=[&](auto&& invoke){
        for(auto& op:ops)invoke(op); // warm cache and workers
        for(int trial=0;trial<3;++trial){
            double total=0;
            for(size_t i=0;i<ops.size();++i){
                auto& op=ops[i];auto t=Clock::now();invoke(op);double sec=elapsed(t);
                if(!std::isfinite(sec)||sec<=0)throw std::runtime_error("timer");
                times[i].push_back(sec);total+=sec;
                for(size_t j=0;j<op.ref.size();++j){
                    double err=std::abs(double(op.ref[j])-op.out[j]);
                    if(!std::isfinite(err)||err>0.001)throw std::runtime_error("projection parity "+op.w->name);
                    maxerr=std::max(maxerr,err);
                }
                if(mode!="blas"&&std::memcmp(op.ref.data(),op.out.data(),op.ref.size()*sizeof(float)))throw std::runtime_error("strict bitwise parity "+op.w->name);
            }
            totals.push_back(total);
        }
    };
    if(mode=="blas"){
        comparison_blas().configure(int(n));
        measure([](Projection& op){comparison_blas().matmul(op.s,op.input.data(),op.w->row.data(),op.out.data());});
    }else{
        StrictFp32Pool pool(n);const bool packed=mode=="packed16";
        measure([&](Projection& op){pool.run(op.s,op.input.data(),packed?op.w->packed.data():op.w->row.data(),op.out.data(),packed);});
    }
    const char* phase=ops.front().s.m==1?"decode":"prefill";
    double sec=median(totals);
    std::cout<<"V91_COMPUTE phase="<<phase<<" mode="<<mode<<" threads="<<n<<" seconds="<<sec<<" max_abs="<<maxerr<<std::endl;
    for(size_t i=0;i<ops.size();++i){
        auto s=ops[i].s;double dt=median(times[i]);
        std::cout<<"V91_MATRIX phase="<<phase<<" name="<<ops[i].w->name<<" mode="<<mode<<" threads="<<n<<" m="<<s.m<<" n="<<s.n<<" k="<<s.k<<" seconds="<<dt<<" gflops="<<2.0*s.m*s.n*s.k/dt/1e9<<std::endl;
    }
    if(sec<best.sec)best={mode,n,sec};
}
void bandwidth(const std::vector<size_t>& threads){
    // 128 MiB source + 128 MiB destination: larger than these CPUs' LLC.
    constexpr size_t count=(128u<<20)/sizeof(uint32_t);
    std::vector<uint32_t> src(count),dst(count);
    for(size_t i=0;i<count;++i)src[i]=uint32_t(i*2654435761u);
    for(size_t n:threads){
        std::vector<double> rates;
        for(int trial=0;trial<4;++trial){
            std::atomic<size_t> ready{0};std::atomic<bool> go{false},abort{false};
            std::vector<std::thread> workers;workers.reserve(n);
            try{
                for(size_t i=0;i<n;++i)workers.emplace_back([&,i]{
                    size_t begin=count*i/n,end=count*(i+1)/n;
                    ready.fetch_add(1,std::memory_order_release);
                    while(!go.load(std::memory_order_acquire))std::this_thread::yield();
                    if(!abort.load(std::memory_order_acquire))std::memcpy(dst.data()+begin,src.data()+begin,(end-begin)*sizeof(uint32_t));
                });
            }catch(...){abort.store(true,std::memory_order_release);go.store(true,std::memory_order_release);for(auto& w:workers)w.join();throw;}
            while(ready.load(std::memory_order_acquire)!=n)std::this_thread::yield();
            auto t=Clock::now();go.store(true,std::memory_order_release);for(auto& w:workers)w.join();
            double sec=elapsed(t);if(!std::isfinite(sec)||sec<=0)throw std::runtime_error("bandwidth timer");
            if(std::memcmp(src.data(),dst.data(),count*sizeof(uint32_t)))throw std::runtime_error("copy parity");
            if(trial)rates.push_back(2.0*count*sizeof(uint32_t)/sec/1e9);
        }
        std::cout<<"V91_MEMORY threads="<<n<<" copy_gbps="<<median(rates)<<" buffer_bytes="<<count*sizeof(uint32_t)<<std::endl;
    }
}
int main(int argc,char** argv){
    try{
        std::cout<<std::setprecision(10);
        if(argc<2||argc>65||runtime_isa()==RuntimeIsa::legacy)throw std::invalid_argument("thread list and SIMD required");
        std::vector<size_t> threads;
        for(int i=1;i<argc;++i){
            std::string v=argv[i];if(v.empty()||v.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("thread count");
            size_t n=std::stoul(v);if(!n||n>64||(!threads.empty()&&n<=threads.back()))throw std::invalid_argument("thread counts increasing");
            threads.push_back(n);
        }
        if(threads.front()!=1)throw std::invalid_argument("one-thread baseline required");
        std::cout<<"V91_ISA="<<runtime_isa_name()<<" LOGICAL="<<std::thread::hardware_concurrency()<<std::endl;
        bandwidth(threads);
        // Identical actual layer-0 weights on all nodes; synthetic fixed activations.
        // q + gate/up/down give useful shape-specific costs, not full layer/token timing.
        std::vector<Matrix> w;w.reserve(4);
        w.emplace_back("model.layers.0.self_attn.q_proj.weight.bin","q",896,896);
        w.emplace_back("model.layers.0.mlp.gate_proj.weight.bin","gate",4864,896);
        w.emplace_back("model.layers.0.mlp.up_proj.weight.bin","up",4864,896);
        w.emplace_back("model.layers.0.mlp.down_proj.weight.bin","down",896,4864);
        std::vector<Projection> decode,prefill;
        for(const auto& m:w){decode.emplace_back(m,1);prefill.emplace_back(m,16);}
        Choice d,p;
        for(size_t n:threads)for(const std::string& mode:{"row","packed16","blas"}){
            run_phase(decode,n,mode,d);run_phase(prefill,n,mode,p);
        }
        std::cout<<"V91_PICK phase=decode mode="<<d.mode<<" threads="<<d.threads<<" seconds="<<d.sec<<std::endl;
        std::cout<<"V91_PICK phase=prefill mode="<<p.mode<<" threads="<<p.threads<<" seconds="<<p.sec<<std::endl;
        std::cout<<"V91_NODE_PROFILE_PASS"<<std::endl;return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
