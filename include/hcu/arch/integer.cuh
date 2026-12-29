// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../common/base_types.cuh"

namespace kittens::arch {
using byte_pair = int __attribute__((ext_vector_type(2)));
using accum_quad = int __attribute__((ext_vector_type(4)));

// Preserve the low 32 bits on overflow on both targets. The immediate
// operands on the newer target are lit, clamp, lts in that order.
template<integer_byte T>
__device__ inline accum_quad mmac_integer(byte_pair a, byte_pair b, accum_quad c) {
#if defined(__HIP_DEVICE_COMPILE__)
#ifdef KITTENS_GFX938
    if constexpr (std::is_same_v<T,int8>)
        return __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a,b,c,true,false,true);
    else return __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(a,b,c,true,false,true);
#else
    if constexpr (std::is_same_v<T,int8>) return __builtin_hcu_mmac_i32_16x16x32_i8(a,b,c);
    else return __builtin_hcu_mmac_i32_16x16x32_u8(a,b,c);
#endif
#else
    (void)a; (void)b; (void)c;
    __builtin_unreachable();
#endif
}
} // namespace kittens::arch
