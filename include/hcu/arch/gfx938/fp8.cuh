// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "OCP FP8 requires KITTENS_GFX938"
#else
#include "intrinsics.cuh"
#include <type_traits>

namespace kittens {
// Only OCP encodings. Raw storage has no implicit numerical conversions.
struct fp8e4m3 { uint8_t bits; };
struct fp8e5m2 { uint8_t bits; };
using bf8 = fp8e5m2;
template<class T> concept fp8_value = std::is_same_v<T,fp8e4m3> || std::is_same_v<T,fp8e5m2>;
template<fp8_value T, int N> struct alignas(N) fp8_pack {
    static_assert(N==2 || N==4);
    T values[N];
};
using fp8e4m3_2 = fp8_pack<fp8e4m3,2>;
using fp8e4m3_4 = fp8_pack<fp8e4m3,4>;
using fp8e5m2_2 = fp8_pack<fp8e5m2,2>;
using fp8e5m2_4 = fp8_pack<fp8e5m2,4>;

namespace arch {
template<fp8_value T>
__host__ __device__ inline float decode_fp8(T x) {
    constexpr bool e5 = std::is_same_v<T,bf8>;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (e5) return __builtin_hcu_cvt_f32_bf8(x.bits,false,0,0);
    else return __builtin_hcu_cvt_f32_fp8(x.bits,false,0,0);
#else
    constexpr int m = e5 ? 2 : 3, bias = e5 ? 15 : 7;
    const uint32_t sign = uint32_t(x.bits & 128)<<24;
    const int mag = x.bits & 127, exp = mag>>m, frac = mag & ((1<<m)-1);
    if (mag > (e5 ? 124 : 126))
        return std::bit_cast<float>(sign | 0x7fc00000u | (frac<<(23-m)));
    if (e5 && mag==124) return std::bit_cast<float>(sign | 0x7f800000u);
    if (!exp) return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(
        float(frac) * (e5 ? 0x1p-16f : 0x1p-9f)));
    return std::bit_cast<float>(sign | uint32_t(exp+127-bias)<<23 | uint32_t(frac)<<(23-m));
#endif
}

// The device pack instruction saturates even infinities. E4's last finite
// code is even (464 ties down), E5's is odd (61440 ties up).
template<fp8_value T, bool Saturate=true>
__host__ __device__ inline T encode_fp8(float x) {
    constexpr bool e5 = std::is_same_v<T,bf8>;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t mag = bits & 0x7fffffffu, sign = (bits>>24) & 128u;
    if constexpr (!Saturate) {
        if (mag<=0x7f800000u && (e5 ? mag>=0x47700000u : mag>0x43e80000u))
            return T{uint8_t(sign | (e5 ? 124 : 127))};
    }
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (e5) return T{uint8_t(__builtin_hcu_cvt_pk_bf8_f32(x,x,0,false))};
    else return T{uint8_t(__builtin_hcu_cvt_pk_fp8_f32(x,x,0,false))};
#else
    constexpr int m = e5 ? 2 : 3, bias = e5 ? 15 : 7, limit = e5 ? 123 : 126;
    if (mag>0x7f800000u) return T{uint8_t(sign | (e5 ? 126 | ((mag>>21)&1) : 127))};
    const int exp = int(mag>>23)-127+bias;
    if (exp < -m) return T{uint8_t(sign)};
    if (exp > (limit>>m)) return T{uint8_t(sign | limit)};
    const int shift = 23-m+(exp<1 ? 1-exp : 0);
    const uint32_t sig = (mag & 0x7fffffu) | 0x800000u;
    uint32_t n = sig>>shift;
    const uint32_t mid = 1u<<(shift-1), rem = sig & (2*mid-1);
    n += rem>mid || (rem==mid && (n&1));
    if (exp>0) n += (exp-1)<<m;
    return T{uint8_t(sign | (n>limit ? limit : n))};
#endif
}

using i32x2 = int __attribute__((ext_vector_type(2)));
template<fp8_value A, fp8_value B>
__device__ inline f32x4 mmac_fp8(i32x2 a, i32x2 b, f32x4 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (std::is_same_v<A,bf8>) {
        if constexpr (std::is_same_v<B,bf8>)
            return __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(a,b,c,true,true);
        else return __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(a,b,c,true,true);
    } else {
        if constexpr (std::is_same_v<B,bf8>)
            return __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(a,b,c,true,true);
        else return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a,b,c,true,true);
    }
#else
    (void)a; (void)b; return c;
#endif
}
} // namespace arch
} // namespace kittens
#endif
