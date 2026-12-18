// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/global/gl.cuh"
#include "shared_to_register.cuh"

namespace kittens {
template<class T, int N, class L, class S, class Coord=coord<rv<T,N,L>>>
__device__ inline void load(rv<T,N,L>& dst, const gl<S,-1,-1,-1,-1>& src, Coord index={}) {
    static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<rv<T,N,L>>>,
                  "Coordinate must be in elements or match the register vector");
    auto p = index.template unit_coord<-1,3>();
    detail::read_vector(dst,&src[p]);
    return;
}

template<class T, int N, class L, class D, class Coord=coord<rv<T,N,L>>>
__device__ inline void store(const gl<D,-1,-1,-1,-1>& dst, const rv<T,N,L>& src, Coord index={}) {
    static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<rv<T,N,L>>>,
                  "Coordinate must be in elements or match the register vector");
    auto p = index.template unit_coord<-1,3>();
    detail::write_vector(&dst[p],src);
    return;
}
} // namespace kittens
