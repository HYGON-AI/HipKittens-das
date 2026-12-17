// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "base_types.cuh"

namespace kittens::base_ops {
struct zero {
    __device__ static float2 op() { return {0.f, 0.f}; }
};
} // namespace kittens::base_ops
