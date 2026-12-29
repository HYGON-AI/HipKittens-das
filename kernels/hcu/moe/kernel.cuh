// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "grouped.cuh"
#include "routing.cuh"
#include "reorder.cuh"

namespace hk_moe {
template<detail::narrow T>
inline void grouped_gemm(view<T> a,view<T> w,view<int> offsets,view<T> out,
                         bool swiglu=false,hipStream_t st=nullptr) {
    detail::launch_product(a,w,offsets,out,{},swiglu,{st});
    return;
}

template<detail::narrow D>
inline void grouped_gemm(view<kittens::int8> a,view<kittens::int8> w,view<int> offsets,
                         view<D> out,scales sc,bool swiglu=false,hipStream_t st=nullptr) {
    detail::launch_product(a,w,offsets,out,sc,swiglu,{st});
    return;
}
} // namespace hk_moe
