// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rv.cuh"
#include "../../../../types/shared/sv.cuh"

namespace kittens {
namespace detail {
template<ducks::rv::all V, class S>
__device__ inline void read_vector(V& dst, const S* src) {
    using T = typename V::T;
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s) {
            int k = V::index(i,s);
            dst.slot(i,s) = k<V::length ? base_types::convertor<T,S>::convert(src[k])
                                        : base_types::constants<T>::zero();
        }
    return;
}

template<class D, ducks::rv::all V>
__device__ inline void write_vector(D* dst, const V& src) {
    if (!V::writer()) return;
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s) {
            int k = V::index(i,s);
            if (k<V::length) dst[k] = base_types::convertor<D,typename V::T>::convert(src.slot(i,s));
        }
    return;
}
} // namespace detail

template<class T, int N, class L, class S>
__device__ inline void load(rv<T,N,L>& dst, const sv<S,N>& src) {
    detail::read_vector(dst,src.data);
    return;
}

template<class T, int N, class L, class D>
__device__ inline void store(sv<D,N>& dst, const rv<T,N,L>& src) {
    detail::write_vector(dst.data,src);
    return;
}
} // namespace kittens
