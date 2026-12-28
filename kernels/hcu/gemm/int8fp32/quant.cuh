// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_int8 {
enum class quantization { token, group128, group128_col };

namespace detail {
template<class D> concept quant_output = std::is_same_v<D,int8>
#ifdef KITTENS_GFX938
    || std::is_same_v<D,fp8e4m3>
#endif
    ;

// Quantization needs a symmetric range. Keep ordinary tile conversions
// independent of this narrower signed minimum.
template<quant_output D>
__device__ inline D encode(float x) {
    if constexpr (std::is_same_v<D,int8>)
        return int8(__builtin_rintf(__builtin_fminf(127.f,__builtin_fmaxf(-127.f,x))));
#ifdef KITTENS_GFX938
    else return arch::encode_fp8<fp8e4m3,true>(x);
#endif
}

template<class D>
__device__ inline float factor(float top) {
    constexpr float bound=std::is_same_v<D,int8> ? 127.f : 448.f;
    return __builtin_fmaxf(top,1e-10f)/bound;
}

struct values8 {
    float x[8];

    template<bool Vec,class T>
    __device__ float load(const T* ptr,int64_t index,int width) {
        T input[8]{};
        if constexpr (Vec) {
            if (index<width)
                __builtin_memcpy(input,__builtin_assume_aligned(ptr+index,16),16);
        } else {
#pragma unroll
            for (int i=0;i<8;++i) if (index+i<width) input[i]=ptr[index+i];
        }
        float top=0.f;
#pragma unroll
        for (int i=0;i<8;++i) {
            float f=base_types::convertor<float,T>::convert(input[i]);
            x[i]=__builtin_isfinite(f) ? f : 0.f;
            top=__builtin_fmaxf(top,__builtin_fabsf(x[i]));
        }
        return top;
    }

    template<bool Vec,class D>
    __device__ void store(D* ptr,int64_t index,int width,float s) const {
        D packed[8];
#pragma unroll
        for (int i=0;i<8;++i) packed[i]=encode<D>(x[i]/s);
        if constexpr (Vec) {
            if (index<width)
                __builtin_memcpy(__builtin_assume_aligned(ptr+index,8),packed,8);
        } else {
#pragma unroll
            for (int i=0;i<8;++i) if (index+i<width) ptr[index+i]=packed[i];
        }
        return;
    }
};

// One DPP row owns a group, including the last short group. No cross-row
// exchange or synchronization. An inactive row can return independently.
template<bool Vec,class T,quant_output D>
__global__ void group_quant(matrix<T> x,D* out,float* scale,int groups,bool column) {
    const int64_t work=int64_t(blockIdx.x)*16+threadIdx.x/16;
    const int64_t row=work/groups;
    if (row>=x.rows()) return;
    const int g=int(work%groups), start=g*128;
    const int width=x.cols()-start<128 ? x.cols()-start : 128;
    const int64_t base=row*x.cols()+start;
    const int i=(laneid()%16)*8;
    values8 v;
    const float top=v.load<Vec>(x.raw_ptr+base,i,width);
    const float s=factor<D>(kittens::detail::reduce16<base_ops::max>(top));
    if (i==0) scale[column ? int64_t(g)*x.rows()+row : work]=s;
    v.store<Vec>(out+base,i,width,s);
    return;
}

template<int Waves>
__device__ inline float row_top(float top) {
    top=kittens::detail::reduce4<base_ops::max>(kittens::detail::reduce16<base_ops::max>(top));
    if constexpr (Waves==4) {
        __shared__ float maxima[4];
        if (!laneid()) maxima[warpid()]=top;
        __syncthreads();
        top=__builtin_fmaxf(__builtin_fmaxf(maxima[0],maxima[1]),__builtin_fmaxf(maxima[2],maxima[3]));
    }
    return top;
}

// Packs==0 streams a wide row twice. Fixed-size rows keep the converted
// samples across the reduction and never reread input.
template<int Waves,int Packs,bool Vec,class T,quant_output D>
__global__ void token_quant(matrix<T> x,D* out,float* scale) {
    static_assert(Waves==1 || Waves==4);
    constexpr int step=Waves*64*8;
    const int64_t row=Waves==1 ? int64_t(blockIdx.x)*4+warpid() : int64_t(blockIdx.x);
    if (row>=x.rows()) return;
    const int width=x.cols();
    const int start=8*(Waves==1 ? laneid() : threadIdx.x);
    const int64_t base=row*width;
    float top=0.f;
    values8 v[Packs ? Packs : 1];
    if constexpr (Packs) {
#pragma unroll
        for (int p=0;p<Packs;++p)
            top=__builtin_fmaxf(top,v[p].template load<Vec>(x.raw_ptr+base,start+p*step,width));
    } else {
        for (int64_t i=start;i<width;i+=step)
            top=__builtin_fmaxf(top,v[0].template load<Vec>(x.raw_ptr+base,i,width));
    }
    const float s=factor<D>(row_top<Waves>(top));
    if (!start) scale[row]=s;
    if constexpr (Packs) {
#pragma unroll
        for (int p=0;p<Packs;++p) v[p].template store<Vec>(out+base,start+p*step,width,s);
    } else {
        for (int64_t i=start;i<width;i+=step) {
            v[0].template load<Vec>(x.raw_ptr+base,i,width);
            v[0].template store<Vec>(out+base,i,width,s);
        }
    }
    return;
}
} // namespace detail

template<class T, detail::quant_output D>
requires (std::is_same_v<T,half> || std::is_same_v<T,bf16>)
inline void dynamic_quant(matrix<T> x, matrix<D> out, matrix<float> scale,
                          quantization how=quantization::token, hipStream_t stream=nullptr) {
    using detail::require;
    using detail::span;
    const bool token=how==quantization::token, column=how==quantization::group128_col;
    require(token || column || how==quantization::group128,"invalid quantization mode");
    require(x.rows()>0 && x.cols()>0 && x.rows()==out.rows() && x.cols()==out.cols(),
            "expected matching positive input and output shapes");
    const int groups=token ? 1 : 1+(x.cols()-1)/128;
    require(scale.rows()==(column ? groups : x.rows()) &&
            scale.cols()==(column ? x.rows() : groups),"invalid scale matrix");
    const int64_t grid=token ? x.rows() : (int64_t(x.rows())*groups+15)/16;
    require(grid<=INT_MAX,"quantization grid too large");
    const span input(x), values(out), factors(scale);
    detail::validate(values,{input,factors},stream);
    require(factors.end<=input.begin || input.end<=factors.begin,"scale overlaps input");
    const bool vec=x.cols()%8==0 && input.begin%16==0 && values.begin%8==0;
    auto run=[&]<bool Vec>() {
        if (!token) {
            detail::group_quant<Vec><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr,groups,column);
        } else if (x.cols()<=512) {
            detail::token_quant<1,1,Vec><<<int((grid+3)/4),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr);
        } else if (x.cols()<=1024) {
            detail::token_quant<1,2,Vec><<<int((grid+3)/4),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr);
        } else if (x.cols()<=2048) {
            detail::token_quant<4,1,Vec><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr);
        } else if (x.cols()<=4096) {
            detail::token_quant<4,2,Vec><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr);
        } else {
            detail::token_quant<4,0,Vec><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr);
        }
        return;
    };
    if (vec) run.template operator()<true>();
    else run.template operator()<false>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_int8
