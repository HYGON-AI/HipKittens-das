// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../layout.cuh"

namespace kittens {
template<class Value, int Rows, int Cols, class Layout = ducks::st_layout::row>
struct alignas(16) st {
    using dtype = Value;
    using layout = Layout;
    static_assert((std::is_same_v<Value,bf16> || std::is_same_v<Value,half>) &&
                  std::is_same_v<layout,ducks::st_layout::row>);
    static_assert(Rows > 0 && Cols > 0 && Rows%16 == 0 && Cols%16 == 0);
    static constexpr int rows = Rows, cols = Cols;
    // Physical storage. Map once in the parent, including for offset subtiles.
    Value data[Rows*Cols];

    __host__ __device__ static constexpr int index(int j) {
        // XOR row bits [3:1] into the 8-byte group within a 64-byte row.
        if constexpr (Cols == 32 && (Rows == 64 || Rows == 32))
            return j ^ ((j >> 4) & 0x1c);
        return j;
    }
    __device__ Value at(int r, int c) const {
        return data[index(r*Cols + c)];
    }
};
template<int R, int C> using st_bf = st<bf16,R,C>;
template<int R, int C> using st_hf = st<half,R,C>;

template<class ST, int Rows, int Cols>
struct st_subtile {
    const ST& parent;
    int row, col;
    __device__ typename ST::dtype at(int r, int c) const {
        return parent.at(row+r,col+c);
    }
};
} // namespace kittens
