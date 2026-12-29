// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../memory/tile/global_to_register.cuh"
#include "../vec/maps.cuh"
#include <new>

namespace kittens {
namespace detail {
template<class L> using opposite = typename ducks::rt_layout::transpose<L>::type;

// Given lane 16*q + 4*b + u, output slot s reads slot u in
// lane 16*b + 4*q + s. XOR selects one bijection per pass.
template<class T, class D, class S>
__device__ inline void exchange_slots(rt_base<T,D>& dst, const rt_base<T,S>& src) {
    const int lane = laneid(), u = lane & 3;
    const int base = ((lane & 12) << 2) | ((lane >> 4) << 2);
    if constexpr (sizeof(T)==2) {
        // Form vertical pairs. Lane parity fixes the low bit of the source slot.
        auto pair = [&](int i) {
            const uint32_t x = std::bit_cast<uint16_t>(src.slot(i)) |
                               (uint32_t(std::bit_cast<uint16_t>(src.slot(i+1))) << 16);
            const uint32_t y = arch::swap_neighbor_lanes(x);
            return (u & 1) ? (x & 0xffff0000u) | (y >> 16) : (x & 0xffffu) | (y << 16);
        };
        const uint32_t a = pair(0), b = pair(2);
        const uint32_t x = arch::shuffle_word((u & 2) ? b : a, base | u);
        const uint32_t y = arch::shuffle_word((u & 2) ? a : b, base | (u ^ 2));
        auto write = [&](int i, uint32_t v) {
            dst.slot(i) = std::bit_cast<T>(uint16_t(v));
            dst.slot(i+1) = std::bit_cast<T>(uint16_t(v >> 16));
        };
        write(0,(u & 2) ? y : x);
        write(2,(u & 2) ? x : y);
    } else {
        const uint32_t a = std::bit_cast<uint32_t>(src.slot(0));
        const uint32_t b = std::bit_cast<uint32_t>(src.slot(1));
        const uint32_t c = std::bit_cast<uint32_t>(src.slot(2));
        const uint32_t d = std::bit_cast<uint32_t>(src.slot(3));
        const uint32_t lo0 = (u & 1) ? b : a, lo1 = (u & 1) ? a : b;
        const uint32_t hi0 = (u & 1) ? d : c, hi1 = (u & 1) ? c : d;
        const uint32_t x = arch::shuffle_word((u & 2) ? hi0 : lo0, base | u);
        const uint32_t y = arch::shuffle_word((u & 2) ? hi1 : lo1, base | (u ^ 1));
        const uint32_t z = arch::shuffle_word((u & 2) ? lo0 : hi0, base | (u ^ 2));
        const uint32_t w = arch::shuffle_word((u & 2) ? lo1 : hi1, base | (u ^ 3));
        const uint32_t p = (u & 2) ? z : x, q = (u & 2) ? w : y;
        const uint32_t r = (u & 2) ? x : z, s = (u & 2) ? y : w;
        dst.slot(0) = std::bit_cast<T>((u & 1) ? q : p);
        dst.slot(1) = std::bit_cast<T>((u & 1) ? p : q);
        dst.slot(2) = std::bit_cast<T>((u & 1) ? s : r);
        dst.slot(3) = std::bit_cast<T>((u & 1) ? r : s);
    }
    return;
}

// View the original array of fragment rows. No smaller rt object lives
// inside that array, so a slice must not type-pun the enclosing tile.
template<class T_, int R, int C, class L, class Fragment>
struct register_rows {
    using T = T_;
    using layout = L;
    static constexpr int rows = R, cols = C, height = R/16, width = C/16;
    using row_vec_layout = typename rt_base<T,L>::row_vec_layout;
    using col_vec_layout = typename rt_base<T,L>::col_vec_layout;
    using row_vec = rv<T,cols,row_vec_layout>;
    using col_vec = rv<T,rows,col_vec_layout>;
    static constexpr int packed_per_tile = 2;
    using dtype = typename rt_base<T,L>::dtype;
    using T2 = dtype;
    Fragment (*tiles)[width];
};
template<byte_value V, int R, int C, class L, class Fragment>
struct register_rows<V,R,C,L,Fragment> {
    using T = V;
    using layout = L;
    using dtype = typename rt_base<T,L>::dtype;
    static constexpr int rows = R, cols = C;
    static constexpr int height = R/rt_base<T,L>::rows, width = C/rt_base<T,L>::cols;
    Fragment (*tiles)[width];
};
} // namespace detail

// idx is in units of Rows. The parent must outlive the view.
template<int Rows, class T, int R, int C, class L>
__device__ inline auto subtile_inplace(rt<T,R,C,L>& src, int idx) {
    static_assert(Rows>0 && Rows%rt_base<T,L>::rows==0 && R%Rows==0, "Invalid register row slice");
    return detail::register_rows<T,Rows,C,L,rt_base<T,L>>{src.tiles+idx*(Rows/rt_base<T,L>::rows)};
}
template<int Rows, class T, int R, int C, class L>
__device__ inline auto subtile_inplace(const rt<T,R,C,L>& src, int idx) {
    static_assert(Rows>0 && Rows%rt_base<T,L>::rows==0 && R%Rows==0, "Invalid register row slice");
    return detail::register_rows<T,Rows,C,L,const rt_base<T,L>>{src.tiles+idx*(Rows/rt_base<T,L>::rows)};
}

template<class D, class S, class L>
requires (!byte_value<D> && !byte_value<S>)
__device__ inline void copy(rt_base<D,L>& dst, const rt_base<S,L>& src) {
    if constexpr (integer_value<D> || integer_value<S>) {
        static_assert(std::is_same_v<L,row_l> || std::is_same_v<L,col_l>);
#pragma unroll
        for (int s=0; s<4; ++s) dst.slot(s) = base_types::convertor<D,S>::convert(src.slot(s));
    } else {
        using convert = base_types::convertor<typename rt_base<D,L>::dtype,typename rt_base<S,L>::dtype>;
#pragma unroll
        for (int i=0; i<2; ++i) dst.data[i] = convert::convert(src.data[i]);
    }
    return;
}

// A writable row view may be a temporary, as in copy(subtile_inplace(...), ...).
template<class D, class S>
requires requires(D& dst, const S& src) { dst.tiles[0][0]; src.tiles[0][0]; } &&
         (!byte_value<typename detail::reg<D>::T> && !byte_value<typename S::T>)
__device__ inline void copy(D&& dst, const S& src) {
    using Tile = std::remove_reference_t<D>;
    static_assert(Tile::rows==S::rows && Tile::cols==S::cols &&
                  std::is_same_v<typename Tile::layout,typename S::layout>);
#pragma unroll
    for (int i=0; i<S::height; ++i)
#pragma unroll
        for (int j=0; j<S::width; ++j) copy(dst.tiles[i][j],src.tiles[i][j]);
    return;
}

template<class T, class L>
requires (!byte_value<T>)
__device__ inline void swap_layout(rt_base<T,detail::opposite<L>>& dst, const rt_base<T,L>& src) {
    detail::exchange_slots(dst,src);
    return;
}

template<class T, int R, int C, class L>
requires (!byte_value<T>)
__device__ inline void swap_layout(rt<T,R,C,detail::opposite<L>>& dst, const rt<T,R,C,L>& src) {
#pragma unroll
    for (int i=0; i<R/16; ++i)
#pragma unroll
        for (int j=0; j<C/16; ++j) swap_layout(dst.tiles[i][j],src.tiles[i][j]);
    return;
}

template<byte_value T, int R, int C, class L>
__device__ inline void swap_layout(rt<T,R,C,detail::opposite<L>>&, const rt<T,R,C,L>&);

// Start the opposite-layout object's lifetime in the same storage. Use
// the returned reference until the original layout has been restored.
template<class T, class L>
requires (!byte_value<T>)
__device__ inline auto& swap_layout_inplace(rt_base<T,L>& src) {
    using Out = rt_base<T,detail::opposite<L>>;
    Out tmp;
    swap_layout(tmp,src);
    return *::new (static_cast<void*>(&src)) Out(tmp);
}
template<class T, int R, int C, class L>
__device__ inline auto& swap_layout_inplace(rt<T,R,C,L>& src) {
    using Out = rt<T,R,C,detail::opposite<L>>;
    Out tmp;
    swap_layout(tmp,src);
    return *::new (static_cast<void*>(&src)) Out(tmp);
}

// A column fragment already represents the transposed row fragment in
// exactly the same slots. Snapshot the grid before replacing a square alias.
template<class T, int R, int C, class L>
__device__ inline void transpose(rt<T,C,R,detail::opposite<L>>& dst, const rt<T,R,C,L>& src) {
    using Out = rt<T,C,R,detail::opposite<L>>;
    Out tmp;
#pragma unroll
    for (int i=0; i<Out::width; ++i)
#pragma unroll
        for (int j=0; j<Out::height; ++j)
#pragma unroll
            for (int p=0; p<2; ++p) tmp.tiles[j][i].data[p] = src.tiles[i][j].data[p];
    ::new (static_cast<void*>(&dst)) Out(tmp);
    return;
}

// Separate non-overlapping tiles, same register layout.
template<class T, int R, int C, class L>
requires (!byte_value<T>)
__device__ inline void transpose_sep(rt<T,C,R,L>& dst, const rt<T,R,C,L>& src) {
#pragma unroll
    for (int i=0; i<R/16; ++i)
#pragma unroll
        for (int j=0; j<C/16; ++j) detail::exchange_slots(dst.tiles[j][i],src.tiles[i][j]);
    return;
}

template<class T, int R, int C, class L>
requires (!byte_value<T>)
__device__ inline auto& transpose_inplace(rt<T,R,C,L>& tile) {
    static_assert(R==C, "In-place transpose requires a square tile");
#pragma unroll
    for (int i=0; i<R/16; ++i) {
        detail::exchange_slots(tile.tiles[i][i],tile.tiles[i][i]);
#pragma unroll
        for (int j=i+1; j<C/16; ++j) {
            const auto tmp = tile.tiles[i][j];
            detail::exchange_slots(tile.tiles[i][j],tile.tiles[j][i]);
            detail::exchange_slots(tile.tiles[j][i],tmp);
        }
    }
    return tile;
}

namespace detail {
template<class D, class S>
concept mask_tiles = tile<D> && tile<S> && compatible<reg<D>,S> &&
    requires(D& dst) {
        requires std::is_same_v<decltype(dst.tiles[0][0].slot(0)),typename S::T&>;
    };

// Coordinates are local to the view. Always copy unmasked slots, including
// when an out-of-range boundary leaves the entire source visible.
template<class D, class S, class F, class Predicate>
__device__ inline void fill_where(D& dst, const S& src, F value, Predicate fill) {
    using T = typename S::T;
    T v;
    if constexpr (std::is_same_v<T,F>) v = value;
    else v = base_types::convertor<T,float>::convert(float(value));
#pragma unroll
    for (int i=0; i<S::height; ++i)
#pragma unroll
        for (int j=0; j<S::width; ++j)
#pragma unroll
            for (int s=0; s<4; ++s) {
                auto xy = lane_offset<typename S::layout>(s);
                dst.tiles[i][j].slot(s) = fill(16*i+xy.x,16*j+xy.y) ? v : src.tiles[i][j].slot(s);
            }
    return;
}
} // namespace detail

// Keep the diagonal starting at (row_idx, 0). Compare differences so that
// even INT_MIN and INT_MAX are valid offsets, without negating row_idx.
template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void tril(D&& dst, const S& src, int row_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int r, int c) { return r-c < row_idx; });
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void triu(D&& dst, const S& src, int row_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int r, int c) { return r-c > row_idx; });
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void make_causal(D&& dst, const S& src, F value=0.f) {
    tril(dst,src,0,value);
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void make_causal_t(D&& dst, const S& src, F value=0.f) {
    triu(dst,src,0,value);
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void right_fill(D&& dst, const S& src, int col_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int, int c) { return c >= col_idx; });
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void left_fill(D&& dst, const S& src, int col_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int, int c) { return c < col_idx; });
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void upper_fill(D&& dst, const S& src, int row_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int r, int) { return r < row_idx; });
    return;
}

template<class D, class S, class F=float>
requires detail::mask_tiles<D,S>
__device__ inline void lower_fill(D&& dst, const S& src, int row_idx, F value=0.f) {
    detail::fill_where(dst,src,value,[=](int r, int) { return r >= row_idx; });
    return;
}
} // namespace kittens
