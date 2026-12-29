// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "rv.cuh"

namespace kittens {
template<class Value, class Layout>
struct rt_base {
    using T = Value;
    using layout = Layout;
    static constexpr bool accumulator = (std::is_same_v<T,float> || std::is_same_v<T,int32>) &&
        (std::is_same_v<layout,col_l>
#ifdef KITTENS_GFX936
         || std::is_same_v<layout,detail::mmac_native_l>
#endif
        );
    static_assert(accumulator ||
                  ((std::is_same_v<T,int32> || std::is_same_v<T,bf16> || std::is_same_v<T,half> || std::is_same_v<T,float>) &&
                   (std::is_same_v<layout,row_l> || std::is_same_v<layout,col_l>)),
                  "Supported fragments: BF16/FP16/FP32/I32 row_l or col_l and native FP32/I32 accumulators");
    using dtype = std::conditional_t<std::is_same_v<T, half>, half_2,
                  std::conditional_t<std::is_same_v<T, bf16>, bf16_2, std::conditional_t<std::is_same_v<T,int32>,int32_2,float2>>>;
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

template<integer_byte Value, class Layout>
struct rt_base<Value,Layout> {
    using T = Value;
    using layout = Layout;
    static constexpr bool row = std::is_same_v<layout,row_l>;
    static_assert(row || std::is_same_v<layout,col_l>, "Supported fragments: integer byte row_l or col_l");
    static constexpr int rows = row ? 16 : 32, cols = row ? 32 : 16;
    static constexpr int elements_per_thread = 8, packed_per_thread = 2, packed_per_tile = 2;
    using dtype = integer_quad<T>;
    dtype data[2];
    __device__ T& slot(int i) { return data[i/4].values[i%4]; }
    __device__ T slot(int i) const { return data[i/4].values[i%4]; }
};

#ifdef KITTENS_GFX938
template<fp8_value Value, class Layout>
struct rt_base<Value,Layout> {
    using T = Value;
    using layout = Layout;
    static constexpr bool row = std::is_same_v<layout,row_l>;
    static_assert(row || std::is_same_v<layout,col_l>, "Supported fragments: FP8 row_l or col_l");
    static constexpr int rows = row ? 16 : 32, cols = row ? 32 : 16;
    static constexpr int elements_per_thread = 8, packed_per_thread = 2, packed_per_tile = 2;
    using dtype = fp8_pack<T,4>;
    dtype data[2];
    __device__ T& slot(int i) { return data[i/4].values[i%4]; }
    __device__ T slot(int i) const { return data[i/4].values[i%4]; }
};
#endif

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

template<byte_value Value, int Rows, int Cols, class Layout>
struct rt<Value,Rows,Cols,Layout> {
    using T = Value;
    using layout = Layout;
    using fragment = rt_base<T,layout>;
    using dtype = typename fragment::dtype;
    static constexpr int tile_size_row = fragment::rows, tile_size_col = fragment::cols;
    static_assert(Rows>0 && Cols>0 && Rows%tile_size_row==0 && Cols%tile_size_col==0,
                  "Invalid FP8 tile dimensions or integer byte tile dimensions");
    static constexpr int rows = Rows, cols = Cols, height = Rows/tile_size_row, width = Cols/tile_size_col;
    static constexpr int packed_per_tile = 2;
    fragment tiles[height][width];
};
template<int R, int C, class L = row_l> using rt_int8 = rt<int8,R,C,L>;
template<int R, int C, class L = row_l> using rt_uint8 = rt<uint8,R,C,L>;
template<int R, int C, class L = row_l> using rt_int32 = rt<int32,R,C,L>;
#ifdef KITTENS_GFX938
template<int R, int C, class L = row_l> using rt_fp8e4m3 = rt<fp8e4m3,R,C,L>;
template<int R, int C, class L = row_l> using rt_fp8e5m2 = rt<fp8e5m2,R,C,L>;
#endif

template<int R, int C, class L = row_l> using rt_bf = rt<bf16,R,C,L>;
template<int R, int C, class L = row_l> using rt_hf = rt<half,R,C,L>;
template<int R, int C, class L = row_l> using rt_fl = rt<float,R,C,L>;
} // namespace kittens
