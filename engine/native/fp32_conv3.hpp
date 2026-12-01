#pragma once
#include "fp32_parallel.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>
namespace cpu_native {
// Single image NCHW, OIHW 3x3 weights, stride 1 / zero padding 1.
// K order is input channel, kernel row, kernel column (strict FP32).
struct Conv3Shape {size_t h,w,ic,oc;};
struct Conv3Report {size_t scratch_bytes,tiles;};
inline void validate_conv3(Conv3Shape s){
    auto hw=checked_elements(s.h,s.w);
    checked_elements(hw,s.ic);checked_elements(hw,s.oc);
    if(s.ic>SIZE_MAX/9)throw std::invalid_argument("conv channels");
    checked_elements(s.oc,s.ic*9);
    if(s.h>size_t(PTRDIFF_MAX-1)||s.w>size_t(PTRDIFF_MAX-1))throw std::invalid_argument("conv spatial bounds");
}
inline void lower_conv3(Conv3Shape s,const float* x,size_t first,size_t rows,float* a){
    const size_t hw=s.h*s.w,k=s.ic*9;
    for(size_t r=0;r<rows;++r){
        const size_t pos=first+r,y=pos/s.w,z=pos%s.w;
        float* dst=a+r*k;
        for(size_t c=0;c<s.ic;++c)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
            const ptrdiff_t sy=ptrdiff_t(y)+dy,sx=ptrdiff_t(z)+dx;
            *dst++=(sy>=0&&sx>=0&&size_t(sy)<s.h&&size_t(sx)<s.w)?x[c*hw+size_t(sy)*s.w+size_t(sx)]:0.f;
        }
    }
}
// Caller owns disjoint arrays. The packed path expects preconverted weights.
// Budget constrains explicit lowering + projection scratch, not full process RSS.
inline Conv3Report conv3_fp32(Conv3Shape s,const float* x,const float* weights,float* out,
                             StrictFp32Pool& pool,size_t budget,bool packed){
    validate_conv3(s);
    if(!x||!weights||!out)throw std::invalid_argument("conv null");
    const size_t hw=s.h*s.w,k=s.ic*9;
    if(packed&&s.oc%16)throw std::invalid_argument("conv packed channels");
    if(k>SIZE_MAX-s.oc||k+s.oc>SIZE_MAX/sizeof(float))throw std::invalid_argument("conv scratch");
    const size_t rowbytes=(k+s.oc)*sizeof(float);
    if(budget<rowbytes)throw std::invalid_argument("conv budget");
    const size_t tile=std::min(hw,budget/rowbytes);
    std::vector<float> a(checked_elements(tile,k)),c(checked_elements(tile,s.oc));
    size_t tiles=0;
    for(size_t first=0;first<hw;){
        const size_t rows=std::min(tile,hw-first);
        lower_conv3(s,x,first,rows,a.data());
        pool.run({rows,s.oc,k},a.data(),weights,c.data(),packed);
        // Output layout remains NCHW for image-model consumers.
        for(size_t oc=0;oc<s.oc;++oc)for(size_t r=0;r<rows;++r)
            out[oc*hw+first+r]=c[r*s.oc+oc];
        first+=rows;++tiles;
    }
    return {tile*rowbytes,tiles};
}
}
