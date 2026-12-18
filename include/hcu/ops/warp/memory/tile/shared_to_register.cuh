// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "global_to_register.cuh"
#include "../../shared/tile/conversions.cuh"
#include "../../register/tile/conversions.cuh"

namespace kittens {
template<int Rows, int Cols, class ST>
__device__ inline void load(rt<typename ST::dtype,Rows,Cols>& dst, const st_subtile<ST,Rows,Cols>& src) {
#pragma unroll
    for (int i=0; i<Rows/16; ++i)
#pragma unroll
        for (int j=0; j<Cols/16; ++j) {
            // A row fragment owns four consecutive elements. Map the entire
            // 8-byte group once, before unpacking its four register slots.
            auto xy = detail::lane_offset<row_l>(0);
            int r = i*16+xy.x, c = j*16+xy.y;
            typename ST::dtype values[4];
            if (src.col % 4 == 0) {
                int addr = ST::index((src.row+r)*ST::cols + src.col+c);
                __builtin_memcpy(values, __builtin_assume_aligned(src.parent.data+addr,8), 8);
            } else {
                // A manually constructed view can straddle two groups.
#pragma unroll
                for (int s=0; s<4; ++s) values[s] = src.at(r,c+s);
            }
#pragma unroll
            for (int s=0; s<4; ++s) dst.tiles[i][j].slot(s) = values[s];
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
    // Each slot is on a different row. Address in the parent, even when
    // a view begins in the middle of an XOR group.
#pragma unroll
    for (int i=0; i<Rows/16; ++i)
#pragma unroll
        for (int j=0; j<Cols/16; ++j)
#pragma unroll
            for (int s=0; s<4; ++s) {
                const auto xy = detail::lane_offset<col_l>(s);
                dst.tiles[i][j].slot(s) = src.at(16*i+xy.x,16*j+xy.y);
            }
    return;
}

template<int Rows, int Cols, class T>
__device__ inline void load(rt<T,Rows,Cols,col_l>& dst, const st<T,Rows,Cols>& src) {
    load(dst,subtile_inplace<Rows,Cols>(src,{0,0}));
    return;
}

template<class T, int Rows, int Cols, class U, class L>
requires ((std::is_same_v<T,U> || std::is_same_v<U,float>) &&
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
            __builtin_memcpy(__builtin_assume_aligned(dst.data+addr,8),values,8);
        }
    return;
}
} // namespace kittens
