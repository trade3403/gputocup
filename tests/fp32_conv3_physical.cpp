#include "../engine/native/fp32_conv3.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
using namespace cpu_native;
using V=std::vector<float>;
static void fill(V& v,std::mt19937& rng){for(auto& x:v)x=float(int(rng()%201)-100)/128.f;}
static V direct(Conv3Shape s,const V& x,const V& w){
    const size_t hw=s.h*s.w,k=s.ic*9;
    V out(hw*s.oc);
    for(size_t o=0;o<s.oc;++o)for(size_t pos=0;pos<hw;++pos){
        float sum=0;size_t p=0;
        for(size_t i=0;i<s.ic;++i)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
            const ptrdiff_t y=ptrdiff_t(pos/s.w)+dy,z=ptrdiff_t(pos%s.w)+dx;
            const float v=(y>=0&&z>=0&&size_t(y)<s.h&&size_t(z)<s.w)?x[i*hw+size_t(y)*s.w+size_t(z)]:0.f;
            sum+=v*w[o*k+p++];
        }
        out[o*hw+pos]=sum;
    }
    return out;
}
int main(){
    try{
        const auto isa=runtime_isa_name();
        if(runtime_isa()==RuntimeIsa::legacy)throw std::runtime_error("SIMD required");
        auto& pool=native_fp32_pool();std::mt19937 rng(42);
        std::cout<<"V86_ISA="<<isa<<" V86_THREADS="<<pool.threads()<<std::endl;
        for(auto s:{Conv3Shape{5,7,3,16},Conv3Shape{1,1,1,32},Conv3Shape{3,2,5,16}}){
            V x(s.h*s.w*s.ic),w(s.oc*s.ic*9),out(s.h*s.w*s.oc);
            fill(x,rng);fill(w,rng);auto ref=direct(s,x,w);
            pack16_inplace(w,s.oc,s.ic*9);
            const size_t b=(s.ic*9+s.oc)*sizeof(float)*2;
            conv3_fp32(s,x.data(),w.data(),out.data(),pool,b,true);
            if(std::memcmp(ref.data(),out.data(),out.size()*sizeof(float)))return 1;
            bool rejected=false;try{conv3_fp32(s,x.data(),w.data(),out.data(),pool,1,true);}catch(const std::invalid_argument&){rejected=true;}
            if(!rejected)return 2;
        }
        constexpr size_t budget=2*1024*1024;
        // Representative SDXL UNet channel/spatial shapes; deterministic
        // synthetic FP32 weights and activations, not a checkpoint replay.
        for(auto s:{Conv3Shape{64,64,320,320},Conv3Shape{32,32,640,640}}){
            const size_t hw=s.h*s.w,k=s.ic*9;
            V x(hw*s.ic),w(s.oc*k),ref(hw*s.oc),out(ref.size());
            fill(x,rng);fill(w,rng);
            auto run=[&](const char* mode,V& y,size_t b,bool packed){
                auto t=std::chrono::steady_clock::now();
                auto report=conv3_fp32(s,x.data(),w.data(),y.data(),pool,b,packed);
                const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
                std::cout<<"V86_CONV h="<<s.h<<" w="<<s.w<<" ic="<<s.ic<<" oc="<<s.oc<<" mode="<<mode<<" seconds="<<sec<<" scratch_bytes="<<report.scratch_bytes<<" tiles="<<report.tiles<<std::endl;
                return report;
            };
            const size_t full=hw*(k+s.oc)*sizeof(float);
            run("full-row",ref,full,false);
            auto row=run("tiled-row",out,budget,false);
            if(row.scratch_bytes>budget||std::memcmp(ref.data(),out.data(),out.size()*sizeof(float)))return 3;
            auto t=std::chrono::steady_clock::now();pack16_inplace(w,s.oc,k);
            std::cout<<"V86_PACK_SECONDS="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<std::endl;
            auto packed=run("tiled-packed",out,budget,true);
            if(packed.scratch_bytes>budget||std::memcmp(ref.data(),out.data(),out.size()*sizeof(float)))return 4;
        }
        std::cout<<"V86_CONV_BITEXACT_PASS"<<std::endl;return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 5;}
}
