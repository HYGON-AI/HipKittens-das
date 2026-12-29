// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../layout.cuh"

namespace kittens {
template<class Value, int B, int D, int R, int C>
struct gl {
    using T = Value;
    using dtype = Value;
    static_assert(fp8_value<T> || integer_value<T> || std::is_same_v<T, bf16> || std::is_same_v<T, half> || std::is_same_v<T, float>);
    static_assert(B == -1 && D == -1 && R == -1 && C == -1, "Use dynamic gl dimensions");
    T* raw_ptr;
    int b, d, r, c;
    __host__ __device__ int batch() const { return b; }
    __host__ __device__ int depth() const { return d; }
    __host__ __device__ int rows() const { return r; }
    __host__ __device__ int cols() const { return c; }
    template<int Axis> __host__ __device__ size_t shape() const {
        static_assert(Axis>=0 && Axis<4);
        return Axis==0 ? b : Axis==1 ? d : Axis==2 ? r : c;
    }
    template<int Axis> __host__ __device__ size_t stride() const {
        static_assert(Axis>=0 && Axis<4);
        if constexpr (Axis==3) return 1;
        else return shape<Axis+1>()*stride<Axis+1>();
    }

    __device__ T& operator[](coord<> i) const {
        return raw_ptr[((size_t(i.b) * d + i.d) * r + i.r) * c + i.c];
    }
};

template<class GL>
inline GL make_gl(uint64_t data, int b, int d, int r, int c) {
    return GL{reinterpret_cast<typename GL::T*>(data), b, d, r, c};
}
} // namespace kittens
