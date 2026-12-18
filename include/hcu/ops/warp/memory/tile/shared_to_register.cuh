// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "global_to_register.cuh"
#include "../../shared/tile/conversions.cuh"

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
} // namespace kittens
