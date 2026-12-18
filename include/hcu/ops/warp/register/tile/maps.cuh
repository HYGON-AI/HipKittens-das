// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rt.cuh"
#include "../vec/maps.cuh"

namespace kittens {
// Keep the native FP32 MMAC accumulator clear independent of public layouts.
template<int R, int C, class L>
__device__ inline void zero(rt_fl<R,C,L>& dst) {
    for (auto& row : dst.tiles)
        for (auto& tile : row)
            for (auto& pair : tile.data) pair = base_ops::zero::op();
    return;
}

namespace detail {
template<bool Row, class D>
using axis_vector = std::conditional_t<Row,typename reg<D>::col_vec,typename reg<D>::row_vec>;

template<bool Row, class Op, tile D, class... X>
requires (compatible<reg<D>,X> && ...)
__device__ inline void axis_map(D& dst, const axis_vector<Row,D>& vec, const X&... x) {
    visit(dst,[&](auto& v,int i,int j,int p) {
        const int k = Row ? i : j;
        typename D::dtype pair;
        if constexpr (axis_vector<Row,D>::is_align) pair = vec[k][p];
        else pair = base_types::packing<typename D::T>::pack(vec[k][0]);
        v = Op::template op<typename D::dtype>(x.tiles[i][j].data[p]...,pair);
        return;
    });
    return;
}
} // namespace detail

template<class Op, detail::tile D, class X>
__device__ inline void row_map(D&& dst, const X& x, const detail::axis_vector<true,D>& vec) {
    detail::axis_map<true,Op>(dst,vec,x);
    return;
}
template<class Op, detail::tile D, class X, class Y>
__device__ inline void row_map(D&& dst, const X& x, const Y& y, const detail::axis_vector<true,D>& vec) {
    detail::axis_map<true,Op>(dst,vec,x,y);
    return;
}
template<detail::tile D>
__device__ inline void broadcast_row(D&& dst, const detail::axis_vector<true,D>& vec) {
    detail::axis_map<true,base_ops::copy>(dst,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void add_row(D&& dst, const X& x, const detail::axis_vector<true,D>& vec) {
    row_map<base_ops::sum>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void sub_row(D&& dst, const X& x, const detail::axis_vector<true,D>& vec) {
    row_map<base_ops::sub>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void mul_row(D&& dst, const X& x, const detail::axis_vector<true,D>& vec) {
    row_map<base_ops::mul>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void div_row(D&& dst, const X& x, const detail::axis_vector<true,D>& vec) {
    row_map<base_ops::div>(dst,x,vec);
    return;
}

template<class Op, detail::tile D, class X>
__device__ inline void col_map(D&& dst, const X& x, const detail::axis_vector<false,D>& vec) {
    detail::axis_map<false,Op>(dst,vec,x);
    return;
}
template<class Op, detail::tile D, class X, class Y>
__device__ inline void col_map(D&& dst, const X& x, const Y& y, const detail::axis_vector<false,D>& vec) {
    detail::axis_map<false,Op>(dst,vec,x,y);
    return;
}
template<detail::tile D>
__device__ inline void broadcast_col(D&& dst, const detail::axis_vector<false,D>& vec) {
    detail::axis_map<false,base_ops::copy>(dst,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void add_col(D&& dst, const X& x, const detail::axis_vector<false,D>& vec) {
    col_map<base_ops::sum>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void sub_col(D&& dst, const X& x, const detail::axis_vector<false,D>& vec) {
    col_map<base_ops::sub>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void mul_col(D&& dst, const X& x, const detail::axis_vector<false,D>& vec) {
    col_map<base_ops::mul>(dst,x,vec);
    return;
}
template<detail::tile D, class X>
__device__ inline void div_col(D&& dst, const X& x, const detail::axis_vector<false,D>& vec) {
    col_map<base_ops::div>(dst,x,vec);
    return;
}
} // namespace kittens
