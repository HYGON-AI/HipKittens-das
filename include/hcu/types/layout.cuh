// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../common/base_types.cuh"

namespace kittens {
namespace ducks {
namespace rt_layout {
struct row {};
struct col {};
template<class L> struct transpose;
template<> struct transpose<row> { using type = col; };
template<> struct transpose<col> { using type = row; };
} // namespace rt_layout
namespace rv_layout {
struct naive {};
struct ortho {};
struct align {};
template<class L> concept all = std::is_same_v<L,naive> || std::is_same_v<L,ortho> ||
                                std::is_same_v<L,align>;
} // namespace rv_layout
namespace st_layout { struct row {}; }
struct default_type {};
} // namespace ducks
using naive_l = ducks::rv_layout::naive;
using ortho_l = ducks::rv_layout::ortho;
using align_l = ducks::rv_layout::align;
using row_l = ducks::rt_layout::row;
using col_l = ducks::rt_layout::col;
namespace detail {
// Accumulator for MMAC without lit/lts. This layout cannot enter a col_l operation.
struct mmac_native_l {};
} // namespace detail

template<class Base = ducks::default_type>
struct coord {
    int b, d, r, c;
    __host__ __device__ coord(int batch, int depth, int row, int col)
        : b(batch), d(depth), r(row), c(col) {}
    __host__ __device__ coord(int depth, int row, int col) : coord(0,depth,row,col) {}
    __host__ __device__ coord(int row, int col) : coord(0,0,row,col) {}
    __host__ __device__ coord(int col=0) : coord(0,0,0,col) {}
    template<class Other>
    __host__ __device__ coord(const coord<Other>& i) : coord(i.b,i.d,i.r,i.c) {}
    static constexpr bool vector_unit = requires { Base::length; };
    template<int RowAxis=(vector_unit ? -1 : 2), int ColAxis=3>
    __host__ __device__ coord<ducks::default_type> unit_coord() const {
        static_assert(ColAxis==3 && RowAxis>=-1 && RowAxis<=2, "Invalid coordinate axes");
        if constexpr (std::is_same_v<Base, ducks::default_type>) return *this;
        else if constexpr (vector_unit) {
            static_assert(RowAxis==-1, "Invalid vector axis");
            return {b, d, r, c * Base::length};
        } else {
            static_assert(RowAxis>=0, "Invalid tile axis");
            return {RowAxis==0 ? b*Base::rows : b, RowAxis==1 ? d*Base::rows : d,
                    RowAxis==2 ? r*Base::rows : r, c*Base::cols};
        }
    }
};
} // namespace kittens
