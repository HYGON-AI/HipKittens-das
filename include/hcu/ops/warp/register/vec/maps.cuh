// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../common/base_ops.cuh"
#include "../../../../types/register/rv.cuh"

namespace kittens::detail {
template<class R>
using reg = std::remove_cvref_t<R>;
template<class R>
concept tile = requires(reg<R>& t) { t.tiles[0][0].data[0]; } &&
    !byte_value<typename reg<R>::T> &&
    (std::is_same_v<typename reg<R>::layout,row_l> || std::is_same_v<typename reg<R>::layout,col_l>);

template<class R>
concept registers = tile<R> || ducks::rv::all<reg<R>>;

// Address a packed tile pair or a vector register with the same visitor.
template<registers R, class F>
__device__ inline void visit(R& dst, F f) {
    if constexpr (tile<R>) {
#pragma unroll
        for (int i=0; i<R::height; ++i)
#pragma unroll
            for (int j=0; j<R::width; ++j)
#pragma unroll
                for (int p=0; p<2; ++p) f(dst.tiles[i][j].data[p],i,j,p);
    } else {
#pragma unroll
        for (int i=0; i<R::outer_dim; ++i)
#pragma unroll
            for (int p=0; p<R::inner_dim; ++p) {
                if (R::index(i)<R::length) f(dst[i][p],i,0,p);
                else dst[i][p] = base_types::constants<typename R::dtype>::zero();
            }
    }
    return;
}

template<class D, class X>
concept compatible = registers<X> && std::is_same_v<typename D::T,typename X::T> &&
    std::is_same_v<typename D::layout,typename X::layout> &&
    ((tile<D> && tile<X> && D::rows==X::rows && D::cols==X::cols) ||
     (ducks::rv::all<D> && ducks::rv::all<X> && D::length==X::length));

template<class D, class X>
__device__ inline auto operand(const X& x, int i, int j, int p) {
    if constexpr (tile<X>) return x.tiles[i][j].data[p];
    else if constexpr (ducks::rv::all<X>) return x[i][p];
    else if constexpr (std::is_same_v<X,typename D::dtype>) return x;
    else if constexpr (std::is_same_v<X,typename D::T>) return base_types::packing<X>::pack(x);
    else return (D::index(i)&1) ? x.y : x.x;
}

template<class F, registers R, class... X>
__device__ inline void apply(R& dst, const X&... x) {
    visit(dst,[&](auto& v,int i,int j,int p) {
        v = F::template op<typename R::dtype>(operand<R>(x,i,j,p)...);
        return;
    });
    return;
}
} // namespace kittens::detail

namespace kittens {
// Elementwise operations are shared by register vectors, tiles and row views.
template<class Op, detail::registers R>
__device__ inline void fill(R&& dst) {
    detail::apply<Op>(dst);
    return;
}

template<class Op, detail::registers R, class X>
requires detail::compatible<detail::reg<R>,X>
__device__ inline void unary_map(R&& dst, const X& src) {
    detail::apply<Op>(dst,src);
    return;
}

template<class Op, detail::registers R, class X, class Y>
requires detail::compatible<detail::reg<R>,X> &&
         (detail::compatible<X,Y> || std::is_same_v<Y,typename X::T2> ||
          std::is_same_v<Y,typename X::T>)
__device__ inline void binary_map(R&& dst, const X& x, const Y& y) {
    detail::apply<Op>(dst,x,y);
    return;
}

template<detail::registers R>
__device__ inline void zero(R&& dst) {
    fill<base_ops::zero>(dst);
    return;
}
template<detail::registers R>
__device__ inline void one(R&& dst) {
    fill<base_ops::one>(dst);
    return;
}
template<detail::registers R>
__device__ inline void ones(R&& dst) {
    fill<base_ops::one>(dst);
    return;
}
template<detail::registers R>
__device__ inline void pos_infty(R&& dst) {
    fill<base_ops::pos_infty>(dst);
    return;
}
template<detail::registers R>
__device__ inline void neg_infty(R&& dst) {
    fill<base_ops::neg_infty>(dst);
    return;
}
template<detail::registers R, class X>
__device__ inline void exp(R&& dst, const X& x) {
    unary_map<base_ops::exp>(dst,x);
    return;
}
template<detail::registers R, class X>
__device__ inline void exp2(R&& dst, const X& x) {
    unary_map<base_ops::exp2>(dst,x);
    return;
}
template<detail::registers R, class X>
__device__ inline void log(R&& dst, const X& x) {
    unary_map<base_ops::log>(dst,x);
    return;
}
template<detail::registers R, class X>
__device__ inline void log2(R&& dst, const X& x) {
    unary_map<base_ops::log2>(dst,x);
    return;
}
template<detail::registers R, class X>
__device__ inline void abs(R&& dst, const X& x) {
    unary_map<base_ops::abs>(dst,x);
    return;
}
template<detail::registers R, class X>
__device__ inline void relu(R&& dst, const X& x) {
    unary_map<base_ops::relu>(dst,x);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void max(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::max>(dst,x,y);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void min(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::min>(dst,x,y);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void add(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::sum>(dst,x,y);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void sub(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::sub>(dst,x,y);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void mul(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::mul>(dst,x,y);
    return;
}
template<detail::registers R, class X, class Y>
__device__ inline void div(R&& dst, const X& x, const Y& y) {
    binary_map<base_ops::div>(dst,x,y);
    return;
}
} // namespace kittens
