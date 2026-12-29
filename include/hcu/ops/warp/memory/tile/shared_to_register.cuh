// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "global_to_register.cuh"
#include "../../shared/tile/conversions.cuh"
#include "../../register/tile/conversions.cuh"

namespace kittens {
template<int Rows, int Cols, class ST>
__device__ inline void load(rt<typename ST::dtype,Rows,Cols>& dst, const st_subtile<ST,Rows,Cols>& src) {
    constexpr int count = rt_base<typename ST::dtype,row_l>::elements_per_thread;
#pragma unroll
    for (int i=0; i<Rows/16; ++i)
#pragma unroll
        for (int j=0; j<Cols/(4*count); ++j) {
            // A row fragment owns consecutive elements. Map the entire
            // 8-byte group once, before unpacking the register slots.
            auto xy = detail::lane_offset<row_l,count>(0);
            int r = i*16+xy.x, c = j*4*count+xy.y;
            typename ST::dtype values[count];
            if (src.col % count == 0) {
                int addr = ST::index((src.row+r)*ST::cols + src.col+c);
                __builtin_memcpy(values, __builtin_assume_aligned(src.parent.data+addr,8), sizeof(values));
            } else {
                // A manually constructed view can straddle two groups.
#pragma unroll
                for (int s=0; s<count; ++s) values[s] = src.at(r,c+s);
            }
#pragma unroll
            for (int s=0; s<count; ++s) dst.tiles[i][j].slot(s) = values[s];
        }
    return;
}

template<int Rows, int Cols, class T>
__device__ inline void load(rt<T,Rows,Cols>& dst, const st<T,Rows,Cols>& src) {
    load(dst,subtile_inplace<Rows,Cols>(src,{0,0}));
    return;
}

template<int Rows, int Cols, class ST>
__device__ inline void load(rt<typename ST::dtype,Rows,Cols,col_l>& dst, const st_subtile<ST,Rows,Cols>& src) {
    constexpr int count = rt_base<typename ST::dtype,row_l>::elements_per_thread;
    // Each slot is on a different row. Address in the parent, even when
    // a view begins in the middle of an XOR group.
#pragma unroll
    for (int i=0; i<Rows/(4*count); ++i)
#pragma unroll
        for (int j=0; j<Cols/16; ++j)
#pragma unroll
            for (int s=0; s<count; ++s) {
                const auto xy = detail::lane_offset<col_l,count>(s);
                dst.tiles[i][j].slot(s) = src.at(4*count*i+xy.x,16*j+xy.y);
            }
    return;
}

template<int Rows, int Cols, class T>
__device__ inline void load(rt<T,Rows,Cols,col_l>& dst, const st<T,Rows,Cols>& src) {
    load(dst,subtile_inplace<Rows,Cols>(src,{0,0}));
    return;
}

template<class T, int Rows, int Cols, class U, class L>
requires (!byte_value<T> && (std::is_same_v<T,U> || std::is_same_v<U,float>) &&
          (std::is_same_v<L,row_l> || std::is_same_v<L,col_l>))
__device__ inline void store(st<T,Rows,Cols>& dst, const rt<U,Rows,Cols,L>& src) {
    using ST = st<T,Rows,Cols>;
    const auto xy = detail::lane_offset<row_l>(0);
#pragma unroll
    for (int i=0; i<Rows/16; ++i)
#pragma unroll
        for (int j=0; j<Cols/16; ++j) {
            rt_base<T,L> narrow;
            copy(narrow,src.tiles[i][j]);
            rt_base<T,row_l> row;
            if constexpr (std::is_same_v<L,col_l>) swap_layout(row,narrow);
            else row = narrow;
            T values[4];
#pragma unroll
            for (int s=0; s<4; ++s) values[s] = row.slot(s);
            const int addr = ST::index((16*i+xy.x)*Cols+16*j+xy.y);
            __builtin_memcpy(__builtin_assume_aligned(dst.data+addr,8),values,sizeof(values));
        }
    return;
}
template<byte_value T, int Rows, int Cols, class L>
__device__ inline void store(st<T,Rows,Cols>& dst, const rt<T,Rows,Cols,L>& src) {
    using F = rt_base<T,L>;
#pragma unroll
    for (int i=0; i<Rows/F::rows; ++i)
#pragma unroll
        for (int j=0; j<Cols/F::cols; ++j) {
            if constexpr (std::is_same_v<L,row_l>) {
                const auto p = detail::lane_offset<L,8>(0);
                int addr = dst.index((i*16+p.x)*Cols + j*32+p.y);
                __builtin_memcpy(__builtin_assume_aligned(dst.data+addr,8),src.tiles[i][j].data,8);
            } else {
#pragma unroll
                for (int s=0; s<8; ++s) {
                    const auto p = detail::lane_offset<L,8>(s);
                    dst.data[dst.index((i*32+p.x)*Cols + j*16+p.y)] = src.tiles[i][j].slot(s);
                }
            }
        }
    return;
}
} // namespace kittens
