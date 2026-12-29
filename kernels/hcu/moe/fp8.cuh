// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "OCP FP8 MoE requires KITTENS_GFX938"
#else
#include "kernel.cuh"

namespace hk_moe {
template<kittens::fp8_value T,detail::narrow D>
inline void grouped_gemm_fp8(view<T> a,view<T> w,view<int> offsets,view<D> out,
                             scales sc,bool swiglu=false,hipStream_t st=nullptr) {
    detail::launch_product(a,w,offsets,out,sc,swiglu,{st});
    return;
}
} // namespace hk_moe
#endif
