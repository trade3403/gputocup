#include "../engine/native/fp32_register.hpp"
#include <ggml.h>
#include <ggml-cpu.h>
#include <cblas.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>
using namespace cpu_native;
using Clock=std::chrono::steady_clock;
MatmulShape shape(const std::string& s){
    if(s=="decode")return {1,768,768};
    if(s=="text")return {77,768,768};
    if(s=="spatial")return {256,320,320};
    if(s=="wide")return {128,1280,1280};
    if(s=="ragged")return {17,257,513};
    throw std::invalid_argument("shape");
}
void fill(float* dst,std::size_t n,std::uint32_t& state){
    for(std::size_t i=0;i<n;++i){
        state^=state<<13;state^=state>>17;state^=state<<5;
        dst[i]=static_cast<float>(static_cast<int>(state%1000)-500)/1009.f;
    }
}
int main(int argc,char** argv){
    try{
        if(argc!=4)throw std::invalid_argument("mode shape trial");
        std::string mode=argv[1],name=argv[2];int trial=std::stoi(argv[3]);
        const bool reg=mode=="strict256"||mode=="strict512"||mode=="fused256"||mode=="fused512";
        const bool fused=mode=="fused256"||mode=="fused512";
        const bool wide=mode=="strict512"||mode=="fused512";
        if(!reg&&mode!="fixed"&&mode!="adaptive"&&mode!="openblas"&&mode!="ggml")throw std::invalid_argument("mode");
        auto s=shape(name);
        const auto na=s.m*s.k,nw=s.n*s.k,nc=s.m*s.n;
        auto start=Clock::now();
        std::vector<float> av,wv,cv,scratch;
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(nullptr,ggml_free);
        ggml_cgraph* graph=nullptr;ggml_cplan plan{};
        std::vector<std::uint8_t> work;
        float *a=nullptr,*w=nullptr,*c=nullptr;
        MatmulTile tile{0,0,true};
        std::size_t cache=64*1024;
#ifdef _SC_LEVEL2_CACHE_SIZE
        long l2=sysconf(_SC_LEVEL2_CACHE_SIZE);
        if(l2>0)cache=std::max<std::size_t>(8*1024,std::min<std::size_t>(256*1024,static_cast<std::size_t>(l2)/4));
#endif
        if(mode=="ggml"){
            ggml_cpu_init();
            const auto capacity=(na+nw+nc)*sizeof(float)+3*ggml_tensor_overhead()+ggml_graph_overhead_custom(16,false)+65536;
            ctx.reset(ggml_init({capacity,nullptr,false}));
            if(!ctx)throw std::runtime_error("ggml init");
            auto* weights=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,s.k,s.n);
            auto* input=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,s.k,s.m);
            auto* output=ggml_mul_mat(ctx.get(),weights,input);
            graph=ggml_new_graph_custom(ctx.get(),16,false);
            ggml_build_forward_expand(graph,output);
            plan=ggml_graph_plan(graph,1,nullptr);
            work.resize(plan.work_size);plan.work_data=work.data();
            a=static_cast<float*>(input->data);w=static_cast<float*>(weights->data);c=static_cast<float*>(output->data);
        }else{
            av.resize(na);wv.resize(nw);cv.resize(nc);
            a=av.data();w=wv.data();c=cv.data();
            if(mode=="fixed"||reg)tile={std::min<std::size_t>(64,s.n),std::min<std::size_t>(64,s.k),false};
            if(mode=="adaptive")tile=select_tile(s,cache,16384);
            if(!tile.direct&&!(fused&&s.m<=2))scratch.resize(tile.n*tile.k);
            if(mode=="openblas")openblas_set_num_threads(1);
        }
        std::uint32_t seed=42;fill(a,na,seed);fill(w,nw,seed);
        double setup=std::chrono::duration<double>(Clock::now()-start).count();
        auto execute=[&]{
            if(reg)fp32_register(s,a,w,c,tile,scratch.data(),scratch.size(),fused,wide);
            else if(mode=="fixed"||mode=="adaptive")fp32_blocked(s,a,w,c,tile,scratch.data(),scratch.size());
            else if(mode=="openblas")cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,s.m,s.n,s.k,1.f,a,s.k,w,s.k,0.f,c,s.n);
            else if(ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS)throw std::runtime_error("ggml compute");
        };
        // FP64 independent reference. Inputs are FP32, no quantization.
        // Library reduction/FMA order may differ. Bit-exact sequential parity is
        // a separate requirement for our own variants, tested below.
        std::vector<double> reference(nc);
        std::vector<float> sequential(nc);
        for(std::size_t i=0;i<s.m;++i)
            for(std::size_t j=0;j<s.n;++j){
                double sum=0;float f=0;
                for(std::size_t k=0;k<s.k;++k){
                    sum+=static_cast<double>(a[i*s.k+k])*w[j*s.k+k];
                    f+=a[i*s.k+k]*w[j*s.k+k];
                }
                reference[i*s.n+j]=sum;sequential[i*s.n+j]=f;
            }
        std::array<double,5> times{};
        double max_abs=0,max_rel_scale=0,sq=0;bool exact=true;
        for(int i=0;i<7;++i){
            start=Clock::now();execute();
            auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            if(i>=2)times[i-2]=elapsed;
            for(std::size_t j=0;j<nc;++j){
                double err=std::abs(static_cast<double>(c[j])-reference[j]);
                if(!std::isfinite(c[j])||err>0.0002+0.00002*std::abs(reference[j]))
                    throw std::runtime_error("FP64 tolerance exceeded");
                max_abs=std::max(max_abs,err);
                max_rel_scale=std::max(max_rel_scale,err/std::max(1.0,std::abs(reference[j])));
                if(i==6)sq+=err*err;
            }
            exact=exact&&std::memcmp(c,sequential.data(),nc*sizeof(float))==0;
        }
        if((mode=="fixed"||mode=="adaptive"||(reg&&!fused))&&!exact)
            throw std::runtime_error("native sequential FP32 parity");
        std::sort(times.begin(),times.end());
        rusage u{};if(getrusage(RUSAGE_SELF,&u))throw std::runtime_error("rusage");
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"shape\":\""<<name<<"\",\"trial\":"<<trial
          <<",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k<<",\"threads\":1,\"median_seconds\":"<<times[2]
          <<",\"gflops\":"<<2.0*s.m*s.n*s.k/times[2]/1e9<<",\"setup_seconds\":"<<setup
          <<",\"isa\":\""<<(reg?register_isa(wide):"library_or_v1")<<"\",\"scratch_bytes\":"<<scratch.size()*sizeof(float)+work.size()<<",\"tile_n\":"<<tile.n<<",\"tile_k\":"<<tile.k
          <<",\"cache_target_bytes\":"<<cache<<",\"peak_rss_kib\":"<<u.ru_maxrss
          <<",\"max_abs_fp64\":"<<max_abs<<",\"max_scaled_error\":"<<max_rel_scale<<",\"rmse_fp64\":"<<std::sqrt(sq/nc)
          <<",\"bit_exact_sequential_fp32\":"<<(exact?"true":"false")<<",\"all_within_tolerance\":true}"<<std::endl;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
