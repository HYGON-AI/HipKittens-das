// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rv.cuh"

namespace kittens {
namespace detail {
// All lanes participate. Select the source register *after* shuffling:
// the requested component is a property of the destination lane.
template<class T>
__device__ inline T vector_peer(T x, int lane) {
    using U = std::conditional_t<sizeof(T)==1,uint8_t,std::conditional_t<sizeof(T)==2,uint16_t,uint32_t>>;
    return std::bit_cast<T>(U(arch::shuffle_word(std::bit_cast<U>(x),lane)));
}

template<ducks::rv::all V>
__device__ inline typename V::T gather(const V& v, int tile, int col) {
    if constexpr (V::is_naive) {
        int i = tile/4;
        auto x = V::index(i)<V::length ? v.slot(i) : base_types::constants<typename V::T>::zero();
        return vector_peer(x,16*(tile%4)+col);
    } else if constexpr (V::is_ortho) {
        return vector_peer(v.slot(tile),col);
    } else {
        auto x = vector_peer(v.slot(tile,0),16*(col/4));
#pragma unroll
        for (int s=1; s<4; ++s) {
            auto y = vector_peer(v.slot(tile,s),16*(col/4));
            if (col%4==s) x = y;
        }
        return x;
    }
}
} // namespace detail

template<class D, class S, int N, class LD, class LS>
__device__ inline void copy(rv<D,N,LD>& dst, const rv<S,N,LS>& src) {
    using V = rv<D,N,LD>;
    using convert = base_types::convertor<D,S>;
    if constexpr (std::is_same_v<LD,LS>) {
#pragma unroll
        for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
            for (int s=0; s<V::slots; ++s)
                dst.slot(i,s) = V::index(i,s)<N ? convert::convert(src.slot(i,s))
                                                : base_types::constants<D>::zero();
    } else if constexpr (V::is_naive) {
#pragma unroll
        for (int i=0; i<V::outer_dim; ++i) {
            auto x = base_types::constants<D>::zero();
#pragma unroll
            for (int q=0; q<4 && 4*i+q<V::tiles; ++q) {
                auto y = detail::gather(src,4*i+q,laneid()%16);
                if (laneid()/16==q) x = convert::convert(y);
            }
            dst.slot(i) = x;
        }
    } else {
#pragma unroll
        for (int i=0; i<V::tiles; ++i)
#pragma unroll
            for (int s=0; s<V::slots; ++s)
                dst.slot(i,s) = convert::convert(detail::gather(src,i,V::index(i,s)%16));
    }
    return;
}
} // namespace kittens
