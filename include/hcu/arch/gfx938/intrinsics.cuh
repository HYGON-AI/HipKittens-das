// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <bit>
#include <cstdint>
#if !defined(KITTENS_GFX938) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__))
#error "HipKittens-das requires gfx938"
#endif

#ifdef KITTENS_GFX936
#error "Select exactly one HCU architecture"
#endif

namespace kittens::arch {
inline constexpr char target[] = "gfx938";
using i16x4 = short __attribute__((ext_vector_type(4)));
using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));
static_assert(sizeof(i16x4) == 8 && sizeof(f16x4) == 8 && sizeof(f32x4) == 16);

// Restrict instruction scheduling only. No wait or workgroup synchronization.
__device__ inline void schedule_boundary() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_hcu_sched_barrier(0);
#endif
    return;
}

__device__ inline f32x4 mmac(i16x4 a, i16x4 b, f32x4 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, true, true);
#else
    (void)a; (void)b; (void)c;
    __builtin_unreachable();
#endif
}

__device__ inline uint32_t bf16_pair_bits(float x, float y) {
#if defined(__HIP_DEVICE_COMPILE__)
    return std::bit_cast<uint32_t>(__builtin_hcu_cvt_pk_bf16_f32(0, x, 0, y, false));
#else
    (void)x; (void)y;
    __builtin_unreachable();
#endif
}

__device__ inline float from_lane(float x, int src) {
    return __shfl(x,src,64);
}

__device__ inline uint32_t shuffle_word(uint32_t word, int lane) {
    return __shfl(word,lane,64);
}

template<int Control>
__device__ inline float permute_row(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return std::bit_cast<float>(__builtin_amdgcn_mov_dpp(
        std::bit_cast<uint32_t>(x),Control,15,15,false));
#else
    (void)x;
    __builtin_unreachable();
#endif
}

__device__ inline uint32_t swap_neighbor_lanes(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_mov_dpp(u, 0xb1, 15, 15, false);
#else
    (void)u;
    __builtin_unreachable();
#endif
}

__device__ inline void wait_lds() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    return;
}

__device__ inline f32x4 mmac_f16(f16x4 a, f16x4 b, f32x4 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(a, b, c, true, true);
#else
    (void)a; (void)b; (void)c;
    __builtin_unreachable();
#endif
}

__host__ __device__ inline uint16_t fp16_bits(float x) {
#if !defined(__HIP_DEVICE_COMPILE__)
    // Host casts canonicalize NaNs. Preserve sign and high payload as on HCU.
    const auto u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return uint16_t(((u >> 16) & 0x8000u) | 0x7e00u | ((u >> 13) & 0x3ffu));
#endif
    return std::bit_cast<uint16_t>(static_cast<_Float16>(x));
}

__device__ inline uint32_t fp16_pair_bits(float x, float y) {
#if defined(__HIP_DEVICE_COMPILE__)
    return std::bit_cast<uint32_t>(__builtin_hcu_cvt_pk_f16_f32(0, x, 0, y, false, 0));
#else
    (void)x; (void)y;
    __builtin_unreachable();
#endif
}

__host__ __device__ inline uint16_t bf16_bits(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_hcu_cvt_bf16_f32(x, false, false);
#else
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
#endif
}
} // namespace kittens::arch
