// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/global/gl.cuh"
#include "../../../../types/shared/st.cuh"

namespace kittens {
// The group is the whole one-dimensional block. All waves participate.
template<int Waves> struct group {
    static_assert(Waves == 4, "Only the four-wave GEMM group is implemented");
    static constexpr int GROUP_THREADS = Waves * WARP_THREADS;
    template<class T> using matrix = gl<T,-1,-1,-1,-1>;
    using source = matrix<bf16>;
    template<class T>
    __host__ __device__ static bool aligned(const matrix<T>& src, int col) {
        static_assert(integer_value<T> || fp8_value<T> || std::is_same_v<T,bf16> || std::is_same_v<T,half>);
        return (reinterpret_cast<uintptr_t>(src.raw_ptr) & 15) == 0 &&
               src.cols() % (16/sizeof(T)) == 0 && col % (16/sizeof(T)) == 0;
    }

    // Vector requires aligned(src,p.c). The two phases can be separated
    // by independent work. tid is local to one four-wave panel team.
    // Both phases must use the same tid in [0,GROUP_THREADS).
    template<int R, int C, bool Vector, class T = bf16>
    struct transfer {
        static_assert(R*C % GROUP_THREADS == 0);
        static constexpr int width = R*C/GROUP_THREADS;
        static_assert(!Vector || (R == 64 && C*sizeof(T) == 64 && width*sizeof(T) == 16 &&
                      alignof(st<T,R,C>) >= 16));
        alignas(16) T values[width];

        __device__ void prefetch(const matrix<T>& src, coord<> p, int tid=threadIdx.x) {
            if constexpr (Vector) {
                const int j = tid * width;
                const auto* in = &src[{p.b,p.d,p.r+j/C,p.c+j%C}];
                __builtin_memcpy(values, __builtin_assume_aligned(in,16), 16);
            } else {
#pragma unroll
                for (int i=0; i<width; ++i) {
                    int j = tid + i*GROUP_THREADS;
                    values[i] = src[{p.b,p.d,p.r+j/C,p.c+j%C}];
                }
            }
            return;
        }

        __device__ void commit(st<T,R,C>& dst, int tid=threadIdx.x) const {
            if constexpr (Vector) {
                const int addr = dst.index(tid * width);
                constexpr int half_width = width/2; // XOR can exchange the two 8 B halves.
                alignas(16) uint64_t halves[2];
                __builtin_memcpy(halves, values, 16);
                if (addr & half_width) {
                    const auto first = halves[0];
                    halves[0] = halves[1];
                    halves[1] = first;
                }
                __builtin_memcpy(__builtin_assume_aligned(dst.data+(addr & ~(width-1)),16), halves, 16);
            } else {
#pragma unroll
                for (int i=0; i<width; ++i) {
                    int j = tid + i*GROUP_THREADS;
                    dst.data[dst.index(j)] = values[i];
                }
            }
            return;
        }
    };

    template<int R, int C, class T, class Coord = coord<st<T,R,C>>>
    __device__ static void load(st<T,R,C>& dst, const matrix<T>& src,
                                Coord idx) {
        static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<st<T,R,C>>>,
                      "Coordinate must be in elements or match the shared tile");
        auto p = idx.unit_coord();
        if constexpr (R == 64 && C*sizeof(T) == 64) {
            if (aligned(src,p.c)) {
                transfer<R,C,true,T> batch;
                batch.prefetch(src,p);
                batch.commit(dst);
                return;
            }
        }
        transfer<R,C,false,T> batch;
        batch.prefetch(src,p);
        batch.commit(dst);
        return;
    }
    template<int R, int C, integer_value T, class Coord = coord<st<T,R,C>>>
    __device__ static void store(const matrix<T>& dst, const st<T,R,C>& src, Coord idx) {
        static_assert(std::is_same_v<Coord,coord<>> || std::is_same_v<Coord,coord<st<T,R,C>>>);
        auto p = idx.unit_coord();
        for (int j=threadIdx.x; j<R*C; j+=GROUP_THREADS)
            dst[{p.b,p.d,p.r+j/C,p.c+j%C}] = src.at(j/C,j%C);
        return;
    }
    __device__ static void sync() {
        __syncthreads();
        return;
    }
};
} // namespace kittens
