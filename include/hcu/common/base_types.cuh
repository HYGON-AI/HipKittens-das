// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#if defined(KITTENS_GFX936) == defined(KITTENS_GFX938)
#error "Select exactly one HCU architecture"
#elif defined(KITTENS_GFX936)
#include "../arch/gfx936/intrinsics.cuh"
#else
#include "../arch/gfx938/intrinsics.cuh"
#endif
#include <hip/hip_bf16.h>
#include <type_traits>

namespace kittens {
using bf16 = __hip_bfloat16;
using bf16_2 = __hip_bfloat162;
static_assert(sizeof(bf16) == 2 && sizeof(bf16_2) == 4 && std::is_trivially_copyable_v<bf16>);
inline constexpr int WARP_THREADS = 64;
__device__ inline int laneid() { return threadIdx.x % WARP_THREADS; }
__device__ inline int warpid() { return threadIdx.x / WARP_THREADS; }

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
} // namespace base_types
} // namespace kittens
