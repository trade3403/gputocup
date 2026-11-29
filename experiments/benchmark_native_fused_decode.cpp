#include "../engine/native/fp32_fused_decode.hpp"
#include "../engine/native/fp32_register.hpp"
#include <cblas.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <sys/resource.h>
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
int main(int argc,char** argv){
    try{
        if(argc!=4)throw std::invalid_argument("mode shape trial");
        std::string mode=argv[1],name=argv[2];int trial=std::stoi(argv[3]);
        bool reuse=mode=="reuse"||mode=="budget"||mode=="transpose"||mode=="small"||mode=="fuseddecode"; bool packed=mode=="stream"||mode=="prepack"||reuse;
        if(!packed&&mode!="strict256"&&mode!="fused256"&&mode!="openblas")throw std::invalid_argument("mode");
        auto s=shape(name);
        std::vector<float> a(s.m*s.k),w(s.n*s.k),c(s.m*s.n);
        std::uint32_t seed=42;
        for(auto* v:{&a,&w})for(auto& x:*v){
            seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
            x=static_cast<float>(static_cast<int>(seed%1000)-500)/1009.f;
        }
        MatmulTile tile{std::min<std::size_t>(64,s.n),std::min<std::size_t>(64,s.k),false};
        std::vector<float> scratch((mode=="small"||mode=="fuseddecode")?0:reuse?(mode=="budget"?packed_workspace:std::max(packed_workspace,reuse_workspace(s))):packed?packed_workspace:(mode=="openblas"||(mode=="fused256"&&s.m<=2)?0:tile.n*tile.k));
        openblas_set_num_threads(1);
        std::unique_ptr<PackedWeights> weights;
        double pack_time=0;
        if(mode=="prepack"){
            auto start=Clock::now();
            weights=std::make_unique<PackedWeights>(s,w.data(),32*1024*1024);
            pack_time=std::chrono::duration<double>(Clock::now()-start).count();
        }
        std::vector<double> reference(c.size());std::vector<float> seq(c.size());
        for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
            double sum=0;float f=0;
            for(std::size_t k=0;k<s.k;++k){sum+=static_cast<double>(a[i*s.k+k])*w[j*s.k+k];f+=a[i*s.k+k]*w[j*s.k+k];}
            reference[i*s.n+j]=sum;seq[i*s.n+j]=f;
        }
        bool reused=false; auto execute=[&]{
            if(mode=="fuseddecode")strict_decode_fused(s,a.data(),w.data(),c.data());else if(mode=="small")strict_small(s,a.data(),w.data(),c.data());else if(mode=="transpose")reused=fp32_transpose_reuse(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size());else if(reuse)reused=fp32_reuse(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size());else if(packed)fp32_packed(s,a.data(),w.data(),c.data(),scratch.data(),scratch.size(),weights.get());
            else if(mode=="openblas")cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,s.m,s.n,s.k,1.f,a.data(),s.k,w.data(),s.k,0.f,c.data(),s.n);
            else fp32_register(s,a.data(),w.data(),c.data(),tile,scratch.data(),scratch.size(),mode=="fused256",false);
        };
        std::array<double,5> times{};double errmax=0;bool exact=true;
        for(int i=0;i<7;++i){
            auto start=Clock::now();execute();
            auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            if(i>=2)times[i-2]=elapsed;
            for(std::size_t j=0;j<c.size();++j){
                auto err=std::abs(static_cast<double>(c[j])-reference[j]);
                if(!std::isfinite(c[j])||err>0.0002+0.00002*std::abs(reference[j]))throw std::runtime_error("FP64 tolerance");
                errmax=std::max(errmax,err);
            }
            exact=exact&&std::memcmp(c.data(),seq.data(),c.size()*sizeof(float))==0;
        }
        if((packed||mode=="strict256")&&!exact)throw std::runtime_error("strict parity");
        std::sort(times.begin(),times.end());
        rusage u{};if(getrusage(RUSAGE_SELF,&u))throw std::runtime_error("rusage");
        std::cout<<std::setprecision(12)<<"{\"mode\":\""<<mode<<"\",\"shape\":\""<<name<<"\",\"trial\":"<<trial
          <<",\"threads\":1,\"isa\":\""<<register_isa(false)<<"\",\"median_seconds\":"<<times[2]
          <<",\"gflops\":"<<2.0*s.m*s.n*s.k/times[2]/1e9<<",\"prepack_seconds\":"<<pack_time
          <<",\"reused\":"<<(reused?"true":"false")<<",\"a_pack_elements\":"<<((mode=="small"||mode=="fuseddecode")?0:packed?(reused?1:(s.n+63)/64)*s.m*s.k:0)<<",\"scratch_bytes\":"<<scratch.size()*sizeof(float)<<",\"packed_weight_bytes\":"<<(weights?weights->bytes():0)
          <<",\"original_weight_bytes\":"<<w.size()*sizeof(float)<<",\"peak_rss_kib\":"<<u.ru_maxrss
          <<",\"max_abs_fp64\":"<<errmax<<",\"bit_exact_sequential_fp32\":"<<(exact?"true":"false")
          <<",\"all_within_tolerance\":true}"<<std::endl;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
