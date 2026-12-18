// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "rv.cuh"

namespace kittens {
template<class Value, class Layout>
struct rt_base {
    using T = Value;
    using layout = Layout;
    static constexpr bool accumulator = std::is_same_v<T,float> &&
        (std::is_same_v<layout,col_l>
#ifdef KITTENS_GFX936
         || std::is_same_v<layout,detail::mmac_native_l>
#endif
        );
    static_assert(accumulator ||
                  ((std::is_same_v<T,bf16> || std::is_same_v<T,half> || std::is_same_v<T,float>) &&
                   (std::is_same_v<layout,row_l> || std::is_same_v<layout,col_l>)),
                  "Supported fragments: BF16/FP16/FP32 row_l or col_l and native FP32 accumulators");
    using dtype = std::conditional_t<std::is_same_v<T, half>, half_2,
                  std::conditional_t<std::is_same_v<T, bf16>, bf16_2, float2>>;
    using T2 = dtype;
    static constexpr int rows = 16, cols = 16, elements_per_thread = 4, packed_per_thread = 2;
    using row_vec_layout = std::conditional_t<std::is_same_v<layout,row_l>,align_l,ortho_l>;
    using col_vec_layout = std::conditional_t<std::is_same_v<layout,row_l>,ortho_l,align_l>;
    using row_vec = rv<T,cols,row_vec_layout>;
    using col_vec = rv<T,rows,col_vec_layout>;
    static constexpr int packed_per_tile = packed_per_thread;
    dtype data[packed_per_thread];

    __device__ T& slot(int s) { return (s & 1) ? data[s/2].y : data[s/2].x; }
    __device__ T slot(int s) const { return (s & 1) ? data[s/2].y : data[s/2].x; }
};

template<class Value, int Rows, int Cols, class Layout = row_l>
struct rt {
    using T = Value;
    using layout = Layout;
    using dtype = typename rt_base<T, layout>::dtype;
    using T2 = dtype;
    static_assert(Rows > 0 && Cols > 0 && Rows % 16 == 0 && Cols % 16 == 0);
    static constexpr int rows = Rows, cols = Cols, height = Rows/16, width = Cols/16;
    static constexpr int tile_size_row = 16, tile_size_col = 16;
    using row_vec_layout = typename rt_base<T,layout>::row_vec_layout;
    using col_vec_layout = typename rt_base<T,layout>::col_vec_layout;
    using row_vec = rv<T,cols,row_vec_layout>;
    using col_vec = rv<T,rows,col_vec_layout>;
    static constexpr int packed_per_tile = 2;
    rt_base<T, layout> tiles[height][width];
};

template<int R, int C, class L = row_l> using rt_bf = rt<bf16,R,C,L>;
template<int R, int C, class L = row_l> using rt_hf = rt<half,R,C,L>;
template<int R, int C, class L = row_l> using rt_fl = rt<float,R,C,L>;
} // namespace kittens
