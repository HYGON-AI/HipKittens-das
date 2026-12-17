// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../common/base_ops.cuh"
#include "../../../../types/register/rt.cuh"

namespace kittens {
template<int R, int C, class L>
__device__ inline void zero(rt_fl<R,C,L>& dst) {
    for (auto& row : dst.tiles)
        for (auto& tile : row)
            for (auto& pair : tile.data) pair = base_ops::zero::op();
    return;
}
} // namespace kittens
