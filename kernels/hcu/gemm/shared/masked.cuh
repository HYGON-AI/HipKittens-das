// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "block.cuh"

namespace hk_gemm {
using G = group<4>;
template<class T> using stage_t = st<T,64,32>;

// x is positive. The launch grid product is checked in int64_t.
__host__ __device__ constexpr int64_t tile_count(int64_t x, int size) {
    return (x-1)/size+1;
}

// One thread owns eight scalar positions, including padding. Overwrite the
// entire swizzled panel on every iteration, even for completely empty rows.
template<class T>
__device__ inline void load_masked(stage_t<T>& dst, mat<T> src, int block, int t) {
#pragma unroll
    for (int i=0; i<64*32/G::GROUP_THREADS; ++i) {
        const int j = threadIdx.x+i*G::GROUP_THREADS;
        const size_t r = size_t(block)*64+j/32;
        const size_t k = size_t(t)*32+j%32;
        T value = std::bit_cast<T>(uint16_t{0});
        if (r < size_t(src.rows()) && k < size_t(src.cols()))
            value = src.raw_ptr[r*src.cols()+k];
        dst.data[stage_t<T>::index(j)] = value;
    }
    return;
}

template<class T>
__device__ inline void store_masked(mat<T> out, const rt_fl<32,32,col_l>& acc, int bm, int bn) {
    const size_t row = size_t(bm)*64+(warpid()/2)*32;
    const size_t col = size_t(bn)*64+(warpid()%2)*32;
#pragma unroll
    for (int i=0; i<2; ++i)
#pragma unroll
        for (int j=0; j<2; ++j)
#pragma unroll
            for (int s=0; s<4; ++s) {
                auto offset = kittens::detail::lane_offset<col_l>(s);
                const size_t r = row+i*16+offset.x, c = col+j*16+offset.y;
                if (r < size_t(out.rows()) && c < size_t(out.cols()))
                    out.raw_ptr[r*out.cols()+c] =
                        base_types::convertor<T,float>::convert(acc.tiles[i][j].slot(s));
            }
    return;
}

template<class Matrix>
__global__ void gemm_masked(Matrix a, Matrix bt, Matrix out) {
    const int gn = tile_count(out.cols(),64);
    const int bm = blockIdx.x/gn, bn = blockIdx.x%gn;
    const int steps = tile_count(a.cols(),32);
    using T = typename Matrix::T;
    __shared__ stage_t<T> as, bs;
#ifdef KITTENS_GFX936
    rt_fl<32,32,kittens::detail::mmac_native_l> acc;
#else
    rt_fl<32,32,col_l> acc;
#endif
    zero(acc);
    for (int t=0; t<steps; ++t) {
        load_masked(as,a,bm,t);
        load_masked(bs,bt,bn,t);
        G::sync(); // Publish both panels, including all padded slots.
        rt<T,32,32> x, y;
        load(x,subtile_inplace<32,32>(as,{warpid()/2,0}));
        load(y,subtile_inplace<32,32>(bs,{warpid()%2,0}));
#ifdef KITTENS_GFX936
        kittens::detail::mma_accumulate(acc,x,y,acc);
#else
        mma_ABt(acc,x,y,acc);
#endif
        G::sync(); // No wave can refill the panels until all reads retire.
    }
#ifdef KITTENS_GFX936
    // All lanes convert once before the per-element store predicates.
    rt_fl<32,32,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    store_masked(out,dst,bm,bn);
#else
    store_masked(out,acc,bm,bn);
#endif
    return;
}
} // namespace hk_gemm
