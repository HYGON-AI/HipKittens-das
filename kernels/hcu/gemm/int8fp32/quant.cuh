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

template<quant_output D>
__device__ inline D encode(float x) {
    if constexpr (std::is_same_v<D,int8>)
        return base_types::convertor<int8,float>::convert(__builtin_fmaxf(-127.f,x));
#ifdef KITTENS_GFX938
    else return arch::encode_fp8<fp8e4m3,true>(x);
#endif
}

// Each wave owns one row or group. Both passes ignore nonfinite samples.
// The scale floor is applied in input units before division.
template<bool Group, class T, quant_output D>
__global__ void quantize(matrix<T> x, D* out, float* scale, int groups, bool column) {
    const int64_t work=int64_t(blockIdx.x)*4+warpid();
    const int64_t r=work/groups;
    if (r>=x.rows()) return;
    const int g=int(work%groups), start=g*128;
    const int width=Group && x.cols()-start>128 ? 128 : x.cols()-start;
    const int64_t base=r*x.cols()+start;
    auto value=[&](int64_t i) {
        float v=base_types::convertor<float,T>::convert(x.raw_ptr[base+i]);
        return __builtin_isfinite(v) ? v : 0.f;
    };
    float top=0.f;
    for (int64_t i=laneid(); i<width; i+=64)
        top=__builtin_fmaxf(top,__builtin_fabsf(value(i)));
    top=kittens::detail::reduce4<base_ops::max>(kittens::detail::reduce16<base_ops::max>(top));
    constexpr float bound=std::is_same_v<D,int8> ? 127.f : 448.f;
    const float s=__builtin_fmaxf(top,1e-10f)/bound;
    if (laneid()==0) scale[column ? int64_t(g)*x.rows()+r : work]=s;
    for (int64_t i=laneid(); i<width; i+=64)
        out[base+i]=encode<D>(value(i)/s);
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
    const int64_t grid=(int64_t(x.rows())*groups+3)/4;
    require(grid<=INT_MAX,"quantization grid too large");
    const span input(x), values(out), factors(scale);
    detail::validate(values,{input,factors},stream);
    require(factors.end<=input.begin || input.end<=factors.begin,"scale overlaps input");
    if (token) detail::quantize<false><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr,1,false);
    else detail::quantize<true><<<int(grid),256,0,stream>>>(x,out.raw_ptr,scale.raw_ptr,groups,column);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_int8
