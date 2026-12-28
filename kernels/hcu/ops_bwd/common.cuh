// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../softmax/kernel.cuh"
#include <algorithm>

namespace hk_ops::backward::impl {
using hk_ops::detail::packet;
using hk_ops::detail::require;

template<class T>
concept activation = std::is_same_v<T,kittens::half> || std::is_same_v<T,kittens::bf16>;

template<int H>
__device__ inline float wave_sum(float x) {
    x=kittens::detail::reduce16<kittens::base_ops::sum>(x);
    if constexpr (H==16) return x;
    auto get=[&](int lane) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x),lane)); };
    return (get(0)+get(16))+(get(32)+get(48));
}

template<class T, int P, bool Aligned=true>
__device__ inline void store(T* ptr, const float (&a)[P]) {
    packet<T,P> z;
    if constexpr (P==1) z.set(0,a[0]);
    else {
#pragma unroll
        for (int i=0; i<P; i+=2) {
            auto bits=hk_ops::softmax::wide::finite_pair<T>(a[i],a[i+1]);
            __builtin_memcpy(z.v+i,&bits,4);
        }
    }
    if constexpr (Aligned) z.write(ptr);
    else __builtin_memcpy(ptr,z.v,sizeof(z.v));
    return;
}
} // namespace hk_ops::backward::impl
