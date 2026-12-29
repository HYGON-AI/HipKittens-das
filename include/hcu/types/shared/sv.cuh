// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../layout.cuh"

namespace kittens {
template<class Value, int Length>
struct alignas(16) sv {
    using T = Value;
    using dtype = T;
    static_assert(integer_value<T> || std::is_same_v<T,float> || std::is_same_v<T,bf16> || std::is_same_v<T,half>);
    static_assert(Length>0 && Length%16==0, "Invalid vector length");
    static constexpr int length = Length;
    T data[Length];
    __device__ T& operator[](int i) { return data[i]; }
    __device__ T operator[](int i) const { return data[i]; }
};
template<int N> using sv_fl = sv<float,N>;
template<int N> using sv_bf = sv<bf16,N>;
template<int N> using sv_hf = sv<half,N>;
} // namespace kittens
