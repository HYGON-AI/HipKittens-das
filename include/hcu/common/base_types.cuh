// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#if defined(KITTENS_GFX936) == defined(KITTENS_GFX938)
#error "Select exactly one HCU architecture"
#elif defined(KITTENS_GFX936)
#include "../arch/gfx936/intrinsics.cuh"
#else
#include "../arch/gfx938/fp8.cuh"
#endif
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <type_traits>

namespace kittens {
using bf16 = __hip_bfloat16;
using bf16_2 = __hip_bfloat162;
using half = __half;
using half_2 = __half2;
static_assert(sizeof(half) == 2 && sizeof(half_2) == 4 &&
              std::is_trivially_copyable_v<half> && std::is_trivially_copyable_v<half_2>);
static_assert(sizeof(bf16) == 2 && sizeof(bf16_2) == 4 && std::is_trivially_copyable_v<bf16>);
inline constexpr int WARP_THREADS = 64;
__device__ inline int laneid() { return threadIdx.x % WARP_THREADS; }
__device__ inline int warpid() { return threadIdx.x / WARP_THREADS; }

#ifndef KITTENS_GFX938
template<class T> concept fp8_value = false;
#endif

using int8 = int8_t;
using uint8 = uint8_t;
using int32 = int32_t;
using int32_2 = int2;
template<class T> concept integer_byte = std::is_same_v<T,int8> || std::is_same_v<T,uint8>;
template<class T> concept byte_value = integer_byte<T> || fp8_value<T>;
template<class T> concept integer_value = integer_byte<T> || std::is_same_v<T,int32>;
template<integer_byte T> struct alignas(2) integer_pair { T x,y; };
template<integer_byte T> struct alignas(4) integer_quad { T values[4]; };
using int8_2 = integer_pair<int8>;
using int8_4 = integer_quad<int8>;
using uint8_2 = integer_pair<uint8>;
using uint8_4 = integer_quad<uint8>;
static_assert(sizeof(int32)==4 && int8(-1)<0 && !fp8_value<int8> && !fp8_value<uint8>);

namespace base_types {
template<class D, class S> struct convertor;
template<class T> struct convertor<T, T> {
    __host__ __device__ static T convert(T x) { return x; }
};
template<> struct convertor<bf16, float> {
    __host__ __device__ static bf16 convert(float x) {
        return std::bit_cast<bf16>(arch::bf16_bits(x));
    }
};
template<> struct convertor<bf16_2, float2> {
    __host__ __device__ static bf16_2 convert(float2 x) {
        return bf16_2{convertor<bf16,float>::convert(x.x), convertor<bf16,float>::convert(x.y)};
    }
};
template<> struct convertor<half, float> {
    __host__ __device__ static half convert(float x) {
        return std::bit_cast<half>(arch::fp16_bits(x));
    }
};
template<> struct convertor<half_2, float2> {
    __host__ __device__ static half_2 convert(float2 x) {
#if defined(__HIP_DEVICE_COMPILE__)
        return std::bit_cast<half_2>(arch::fp16_pair_bits(x.x,x.y));
#else
        return half_2{convertor<half,float>::convert(x.x), convertor<half,float>::convert(x.y)};
#endif
    }
};
template<> struct convertor<float, half> {
    __host__ __device__ static float convert(half x) { return __half2float(x); }
};
template<> struct convertor<float2, half_2> {
    __host__ __device__ static float2 convert(half_2 x) {
        return {__half2float(x.x), __half2float(x.y)};
    }
};
template<> struct convertor<float, bf16> {
    __host__ __device__ static float convert(bf16 x) {
        return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(x)) << 16);
    }
};
template<> struct convertor<float2, bf16_2> {
    __host__ __device__ static float2 convert(bf16_2 x) {
        return {convertor<float,bf16>::convert(x.x), convertor<float,bf16>::convert(x.y)};
    }
};

template<class D, class S, class F>
struct via_fp32 {
    __host__ __device__ static D convert(S x) {
        return convertor<D,F>::convert(convertor<F,S>::convert(x));
    }
};
template<> struct convertor<bf16, half> : via_fp32<bf16,half,float> {};
template<> struct convertor<half, bf16> : via_fp32<half,bf16,float> {};
template<> struct convertor<bf16_2, half_2> : via_fp32<bf16_2,half_2,float2> {};
template<> struct convertor<half_2, bf16_2> : via_fp32<half_2,bf16_2,float2> {};

#ifdef KITTENS_GFX938
template<fp8_value S> struct convertor<float,S> {
    __host__ __device__ static float convert(S x) { return arch::decode_fp8(x); }
};
template<fp8_value D> struct convertor<D,float> {
    __host__ __device__ static D convert(float x) { return arch::encode_fp8<D>(x); }
};
template<class D, class S>
requires ((fp8_value<D> && (std::is_same_v<S,half> || std::is_same_v<S,bf16>)) ||
          (fp8_value<S> && (std::is_same_v<D,half> || std::is_same_v<D,bf16>)) ||
          (fp8_value<D> && fp8_value<S> && !std::is_same_v<D,S>))
struct convertor<D,S> : via_fp32<D,S,float> {};
#endif

// Convert via FP32 with saturation and ties to even. Same-type copies preserve bits.
template<class D, class S>
requires (!std::is_same_v<D,S> && (integer_value<D> || integer_value<S>) &&
          (integer_value<D> || fp8_value<D> || std::is_same_v<D,float> ||
           std::is_same_v<D,half> || std::is_same_v<D,bf16>) &&
          (integer_value<S> || fp8_value<S> || std::is_same_v<S,float> ||
           std::is_same_v<S,half> || std::is_same_v<S,bf16>))
struct convertor<D,S> {
    __host__ __device__ static D convert(S x) {
        float f;
        if constexpr (integer_value<S>) f = float(x);
        else f = convertor<float,S>::convert(x);
        if constexpr (integer_value<D>) {
            constexpr int lo = std::is_same_v<D,int32> ? INT32_MIN : std::is_same_v<D,int8> ? -128 : 0;
            constexpr int hi = std::is_same_v<D,int32> ? INT32_MAX : std::is_same_v<D,int8> ? 127 : 255;
            if (f!=f) return 0;
            if (f<=float(lo)) return D(lo);
            if (f>=float(hi)) return D(hi);
            int i = int(f);
            float delta = f-float(i);
            if (delta>0.5f || (delta==0.5f && (i&1))) ++i;
            if (delta< -0.5f || (delta== -0.5f && (i&1))) --i;
            return D(i);
        } else return convertor<D,float>::convert(f);
    }
};

template<class S, class P>
struct pair_traits {
    using unpacked_type = S;
    using packed_type = P;
    __host__ __device__ static P pack(S x) { return {x,x}; }
    __host__ __device__ static P pack(S x, S y) { return {x,y}; }
};
template<class T> struct packing;
template<integer_byte T> struct packing<T> : pair_traits<T,integer_pair<T>> {};
template<integer_byte T> struct packing<integer_pair<T>> : packing<T> {};
template<integer_byte T> struct packing<integer_quad<T>> {
    using unpacked_type = T;
    using packed_type = integer_quad<T>;
    __host__ __device__ static packed_type pack(T x) { return {{x,x,x,x}}; }
};
template<> struct packing<int32> : pair_traits<int32,int32_2> {};
template<> struct packing<int32_2> : packing<int32> {};
template<> struct packing<bf16> : pair_traits<bf16,bf16_2> {};
template<> struct packing<bf16_2> : packing<bf16> {};
template<> struct packing<half> : pair_traits<half,half_2> {};
template<> struct packing<half_2> : packing<half> {};
template<> struct packing<float> : pair_traits<float,float2> {};
template<> struct packing<float2> : packing<float> {};

template<class T>
struct constants {
    using S = typename packing<T>::unpacked_type;
    __host__ __device__ static T make(float x) {
        S v = convertor<S,float>::convert(x);
        if constexpr (std::is_same_v<T,S>) return v;
        else return packing<T>::pack(v);
    }
    __host__ __device__ static T zero() { return make(0.f); }
    __host__ __device__ static T one() { return make(1.f); }
    __host__ __device__ static T pos_infty() { return make(__builtin_inff()); }
    __host__ __device__ static T neg_infty() { return make(-__builtin_inff()); }
};
} // namespace base_types
} // namespace kittens
