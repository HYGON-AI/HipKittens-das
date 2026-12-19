// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/global/gl.cuh"
#include "../../../../types/register/rt.cuh"

namespace kittens {
namespace detail {
template<class Layout, int Slots=4>
__device__ inline int2 lane_offset(int s) {
    static_assert(std::is_same_v<Layout,row_l> || std::is_same_v<Layout,col_l>,
                  "Convert native MMAC layout before memory operations");
    const int r = laneid() % 16, k = Slots * (laneid() / 16) + s;
    if constexpr (std::is_same_v<Layout, row_l>) return {r, k};
    else return {k, r};
}
} // namespace detail

// Braced indices default to tile units. Deduce explicitly typed indices
// before coord's converting constructor can erase their units.
template<int Axis=2, class T, int R, int C, class L, class Coord = coord<rt<T,R,C,L>>>
__device__ inline void load(rt<T,R,C,L>& dst, const gl<T,-1,-1,-1,-1>& src,
                            Coord index) {
    static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<rt<T,R,C,L>>>,
                  "Coordinate must be in elements or match the register tile");
    static_assert(Axis>=0 && Axis<=2, "Invalid tile axis");
    using F = rt_base<T,L>;
    auto p = index.template unit_coord<Axis,3>();
#pragma unroll
    for (int i=0; i<R/F::rows; ++i)
#pragma unroll
        for (int j=0; j<C/F::cols; ++j)
#pragma unroll
            for (int s=0; s<F::elements_per_thread; ++s) {
                auto offset = detail::lane_offset<L,F::elements_per_thread>(s);
                dst.tiles[i][j].slot(s) = src[{p.b+(Axis==0 ? F::rows*i+offset.x : 0),
                     p.d+(Axis==1 ? F::rows*i+offset.x : 0),
                     p.r+(Axis==2 ? F::rows*i+offset.x : 0), p.c+F::cols*j+offset.y}];
            }
    return;
}

template<int Axis=2, class U, class T, int R, int C, class L, class Coord = coord<rt<T,R,C,L>>>
__device__ inline void store(const gl<U,-1,-1,-1,-1>& dst, const rt<T,R,C,L>& src,
                             Coord index) {
    static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<rt<T,R,C,L>>>,
                  "Coordinate must be in elements or match the register tile");
    static_assert(Axis>=0 && Axis<=2, "Invalid tile axis");
    using F = rt_base<T,L>;
    auto p = index.template unit_coord<Axis,3>();
#pragma unroll
    for (int i=0; i<R/F::rows; ++i)
#pragma unroll
        for (int j=0; j<C/F::cols; ++j)
#pragma unroll
            for (int s=0; s<F::elements_per_thread; ++s) {
                auto offset = detail::lane_offset<L,F::elements_per_thread>(s);
                dst[{p.b+(Axis==0 ? F::rows*i+offset.x : 0),
                     p.d+(Axis==1 ? F::rows*i+offset.x : 0),
                     p.r+(Axis==2 ? F::rows*i+offset.x : 0), p.c+F::cols*j+offset.y}] =
                    base_types::convertor<U,T>::convert(src.tiles[i][j].slot(s));
            }
    return;
}
} // namespace kittens
