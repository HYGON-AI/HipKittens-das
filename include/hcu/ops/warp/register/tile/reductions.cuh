// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "maps.cuh"
#include "../vec/reductions.cuh"

namespace kittens {
namespace detail {
// Output layout tells us whether each lane owns one result across the four
// quarters (ortho) or four results duplicated across a 16-lane row (align).
template<bool Row, class Op, tile X>
__device__ inline void axis_reduce(axis_vector<Row,X>& dst, const X& src,
                                   const axis_vector<Row,X>* accum) {
    using V = axis_vector<Row,X>;
    using up = base_types::convertor<float,typename V::T>;
    constexpr int count = Row ? X::width : X::height;
#pragma unroll
    for (int i=0; i<V::outer_dim; ++i)
#pragma unroll
        for (int s=0; s<V::slots; ++s) {
            auto read = [&](int k,int q) {
                return up::convert(src.tiles[Row ? i : k][Row ? k : i].slot(q));
            };
            float x = read(0,s);
#pragma unroll
            for (int k=0; k<count; ++k) {
                if (k) x = Op::eval(x,read(k,s));
                if constexpr (V::is_ortho) {
#pragma unroll
                    for (int q=1; q<4; ++q) x = Op::eval(x,read(k,q));
                }
            }
            if constexpr (V::is_align) x = reduce16<Op>(x);
            else x = reduce4<Op>(x);
            if (accum) x = Op::eval(x,up::convert(accum->slot(i,s)));
            dst.slot(i,s) = rounded_result<typename V::T>(x);
        }
    return;
}
} // namespace detail

template<detail::tile X>
__device__ inline void row_max(typename X::col_vec& dst, const X& src) {
    detail::axis_reduce<true,base_ops::max>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void row_max(typename X::col_vec& dst, const X& src, const typename X::col_vec& accum) {
    detail::axis_reduce<true,base_ops::max>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void col_max(typename X::row_vec& dst, const X& src) {
    detail::axis_reduce<false,base_ops::max>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void col_max(typename X::row_vec& dst, const X& src, const typename X::row_vec& accum) {
    detail::axis_reduce<false,base_ops::max>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void row_min(typename X::col_vec& dst, const X& src) {
    detail::axis_reduce<true,base_ops::min>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void row_min(typename X::col_vec& dst, const X& src, const typename X::col_vec& accum) {
    detail::axis_reduce<true,base_ops::min>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void col_min(typename X::row_vec& dst, const X& src) {
    detail::axis_reduce<false,base_ops::min>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void col_min(typename X::row_vec& dst, const X& src, const typename X::row_vec& accum) {
    detail::axis_reduce<false,base_ops::min>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void row_sum(typename X::col_vec& dst, const X& src) {
    detail::axis_reduce<true,base_ops::sum>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void row_sum(typename X::col_vec& dst, const X& src, const typename X::col_vec& accum) {
    detail::axis_reduce<true,base_ops::sum>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void col_sum(typename X::row_vec& dst, const X& src) {
    detail::axis_reduce<false,base_ops::sum>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void col_sum(typename X::row_vec& dst, const X& src, const typename X::row_vec& accum) {
    detail::axis_reduce<false,base_ops::sum>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void row_prod(typename X::col_vec& dst, const X& src) {
    detail::axis_reduce<true,base_ops::mul>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void row_prod(typename X::col_vec& dst, const X& src, const typename X::col_vec& accum) {
    detail::axis_reduce<true,base_ops::mul>(dst,src,&accum);
    return;
}

template<detail::tile X>
__device__ inline void col_prod(typename X::row_vec& dst, const X& src) {
    detail::axis_reduce<false,base_ops::mul>(dst,src,nullptr);
    return;
}
template<detail::tile X>
__device__ inline void col_prod(typename X::row_vec& dst, const X& src, const typename X::row_vec& accum) {
    detail::axis_reduce<false,base_ops::mul>(dst,src,&accum);
    return;
}
} // namespace kittens
