// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "base_types.cuh"

namespace kittens::base_ops {
struct zero {
    template<class T=float2> __device__ static T op() { return base_types::constants<T>::zero(); }
};
struct one {
    template<class T=float2> __device__ static T op() { return base_types::constants<T>::one(); }
};
struct pos_infty {
    template<class T=float2> __device__ static T op() { return base_types::constants<T>::pos_infty(); }
};
struct neg_infty {
    template<class T=float2> __device__ static T op() { return base_types::constants<T>::neg_infty(); }
};
struct copy {
    template<class T> __device__ static T op(T x) { return x; }
};
struct copy2 {
    template<class T> __device__ static T op(T, T y) { return y; }
};

// Compute in FP32 and round just once per operation. Keep packed components
// independent, including NaN classification and signed zeros.
template<class F>
struct elementwise {
    template<class T, class... Args>
    __device__ static T op(T x, Args... rest) {
        static_assert((std::is_same_v<T,Args> && ...));
        using namespace base_types;
        if constexpr (std::is_same_v<T,typename packing<T>::packed_type>) {
            using V = typename packing<T>::unpacked_type;
            using up = convertor<float,V>;
            return convertor<T,float2>::convert({
                F::eval(up::convert(x.x), up::convert(rest.x)...),
                F::eval(up::convert(x.y), up::convert(rest.y)...)});
        } else {
            using up = convertor<float,T>;
            return convertor<T,float>::convert(F::eval(up::convert(x),up::convert(rest)...));
        }
    }
};

struct sum : elementwise<sum> {
    __device__ static float eval(float a, float b) { return a+b; }
};
struct sub : elementwise<sub> {
    __device__ static float eval(float a, float b) { return a-b; }
};
struct mul : elementwise<mul> {
    __device__ static float eval(float a, float b) { return a*b; }
};
struct div : elementwise<div> {
    __device__ static float eval(float a, float b) { return a/b; }
};
struct abs : elementwise<abs> {
    __device__ static float eval(float a) { return fabsf(a); }
};
struct exp : elementwise<exp> {
    __device__ static float eval(float a) { return expf(a); }
};
struct exp2 : elementwise<exp2> {
    __device__ static float eval(float a) { return exp2f(a); }
};
struct log : elementwise<log> {
    __device__ static float eval(float a) { return logf(a); }
};
struct log2 : elementwise<log2> {
    __device__ static float eval(float a) { return log2f(a); }
};
struct fma_AxBtC : elementwise<fma_AxBtC> {
    __device__ static float eval(float a, float b, float c) { return fmaf(a,b,c); }
};
struct fma_AxCtB : elementwise<fma_AxCtB> {
    __device__ static float eval(float a, float b, float c) { return fmaf(a,c,b); }
};
struct max : elementwise<max> {
    __device__ static float eval(float a, float b) {
        // Equal nonzero values have identical bits. For opposite zeros,
        // AND keeps +0 regardless of the order of the operands.
        uint32_t tie = std::bit_cast<uint32_t>(a) & std::bit_cast<uint32_t>(b);
        float value = a==b ? std::bit_cast<float>(tie) : fmaxf(a,b);
        return __builtin_isunordered(a,b) ? a+b : value;
    }
};
struct min : elementwise<min> {
    __device__ static float eval(float a, float b) {
        // Equal nonzero values have identical bits. For opposite zeros,
        // OR keeps -0 regardless of the order of the operands.
        uint32_t tie = std::bit_cast<uint32_t>(a) | std::bit_cast<uint32_t>(b);
        float value = a==b ? std::bit_cast<float>(tie) : fminf(a,b);
        return __builtin_isunordered(a,b) ? a+b : value;
    }
};
struct relu : elementwise<relu> {
    __device__ static float eval(float a) { return max::eval(a,0.f); }
};
} // namespace kittens::base_ops
