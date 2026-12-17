// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/shared/st.cuh"

namespace kittens {
template<int Rows, int Cols, class ST>
__device__ inline st_subtile<ST,Rows,Cols> subtile_inplace(const ST& src, int2 pos) {
    static_assert(Rows>0 && Cols>0 && Rows%16==0 && Cols%16==0);
    static_assert(ST::rows%Rows==0 && ST::cols%Cols==0);
    return {src, pos.x*Rows, pos.y*Cols};
}
} // namespace kittens
