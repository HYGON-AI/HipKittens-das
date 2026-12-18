// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../common/base_ops.cuh"
#include "../../../../types/register/rv.cuh"

namespace kittens {
namespace detail {
// Each rotation halves the period of the partials. The last two controls
// exchange positions 0/2 and 1/3, then adjacent positions within each quad.
template<class Op>
__device__ inline float reduce16(float x) {
    x = Op::eval(x,arch::permute_row<0x128>(x));
    x = Op::eval(x,arch::permute_row<0x124>(x));
    x = Op::eval(x,arch::permute_row<0x4e>(x));
    return Op::eval(x,arch::permute_row<0xb1>(x));
}

template<class Op>
__device__ inline float reduce4(float x) {
    x = Op::eval(x,arch::from_lane(x,laneid()^32));
    return Op::eval(x,arch::from_lane(x,laneid()^16));
}

// Replicated lanes may see NaN operands in a different order.
template<class T>
__device__ inline T rounded_result(float x) {
    return base_types::convertor<T,float>::convert(__builtin_isnan(x) ? __builtin_nanf("") : x);
}

template<class Op, ducks::rv::all V>
__device__ inline float vector_reduce(const V& src) {
    using up = base_types::convertor<float,typename V::T>;
    // Only the last naive register can be partial. For a short vector the
    // unused 16-lane groups stay separate and never enter a valid sum.
    float x = laneid()<V::length || !V::is_naive ? up::convert(src.slot(0)) : 0.f;
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s)
            if ((i || s) && V::index(i,s)<V::length)
                x = Op::eval(x,up::convert(src.slot(i,s)));
    if constexpr (V::is_align) return reduce4<Op>(x);
    x = reduce16<Op>(x);
    if constexpr (V::is_ortho) return x;
    if constexpr (V::length>=64) return reduce4<Op>(x);
    if constexpr (V::length==48) {
        float peer = arch::from_lane(x,laneid()^32);
        if (laneid()<16) x = Op::eval(x,peer);
    }
    if constexpr (V::length>=32) x = Op::eval(x,arch::from_lane(x,laneid()^16));
    return arch::from_lane(x,0);
}
} // namespace detail

template<ducks::rv::all V>
__device__ inline void max(typename V::T& dst, const V& src) {
    dst = detail::rounded_result<typename V::T>(detail::vector_reduce<base_ops::max>(src));
    return;
}
template<ducks::rv::all V>
__device__ inline void max(typename V::T& dst, const V& src, typename V::T accum) {
    float x = detail::vector_reduce<base_ops::max>(src);
    dst = detail::rounded_result<typename V::T>(
        base_ops::max::eval(x,base_types::convertor<float,typename V::T>::convert(accum)));
    return;
}

template<ducks::rv::all V>
__device__ inline void min(typename V::T& dst, const V& src) {
    dst = detail::rounded_result<typename V::T>(detail::vector_reduce<base_ops::min>(src));
    return;
}
template<ducks::rv::all V>
__device__ inline void min(typename V::T& dst, const V& src, typename V::T accum) {
    float x = detail::vector_reduce<base_ops::min>(src);
    dst = detail::rounded_result<typename V::T>(
        base_ops::min::eval(x,base_types::convertor<float,typename V::T>::convert(accum)));
    return;
}

template<ducks::rv::all V>
__device__ inline void sum(typename V::T& dst, const V& src) {
    dst = detail::rounded_result<typename V::T>(detail::vector_reduce<base_ops::sum>(src));
    return;
}
template<ducks::rv::all V>
__device__ inline void sum(typename V::T& dst, const V& src, typename V::T accum) {
    float x = detail::vector_reduce<base_ops::sum>(src);
    dst = detail::rounded_result<typename V::T>(
        base_ops::sum::eval(x,base_types::convertor<float,typename V::T>::convert(accum)));
    return;
}

template<ducks::rv::all V>
__device__ inline void prod(typename V::T& dst, const V& src) {
    dst = detail::rounded_result<typename V::T>(detail::vector_reduce<base_ops::mul>(src));
    return;
}
template<ducks::rv::all V>
__device__ inline void prod(typename V::T& dst, const V& src, typename V::T accum) {
    float x = detail::vector_reduce<base_ops::mul>(src);
    dst = detail::rounded_result<typename V::T>(
        base_ops::mul::eval(x,base_types::convertor<float,typename V::T>::convert(accum)));
    return;
}
} // namespace kittens
