// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rt.cuh"

namespace kittens {
namespace detail {
#ifdef KITTENS_GFX936
using acc_layout = mmac_native_l;

// Each pass pairs n_hi and m_lo by their XOR. Permute the four local
// slots with two conditional swaps per value, before and after the shuffle.
template<int M, int N, class To, class From>
__device__ inline void convert_layout(rt_fl<M,N,To>& dst, const rt_fl<M,N,From>& src) {
    constexpr bool to_col = std::is_same_v<To,col_l> && std::is_same_v<From,mmac_native_l>;
    static_assert(to_col || (std::is_same_v<To,mmac_native_l> && std::is_same_v<From,col_l>));
    const int lane = laneid();
    const int d0 = lane & 3, d1 = (lane >> 2) & 3, d2 = lane >> 4;
    const int in = to_col ? d0 : d1;
    const int out = to_col ? d1 : d0;
#pragma unroll
    for (int i=0; i<M/16; ++i)
#pragma unroll
        for (int j=0; j<N/16; ++j) {
            const auto& f0 = src.tiles[i][j];
            const float x0 = f0.slot(0), x1 = f0.slot(1), x2 = f0.slot(2), x3 = f0.slot(3);
            const float a0 = (in & 1) ? x1 : x0;
            const float a1 = (in & 1) ? x0 : x1;
            const float a2 = (in & 1) ? x3 : x2;
            const float a3 = (in & 1) ? x2 : x3;
            auto peer = [&](float v, int p) {
                const int from = to_col ? (d0<<4) | (d2<<2) | (d1^p)
                                        : (d1<<4) | ((d0^p)<<2) | d2;
                return arch::from_lane(v,from);
            };
            const float b0 = peer((in & 2) ? a2 : a0,0);
            const float b1 = peer((in & 2) ? a3 : a1,1);
            const float b2 = peer((in & 2) ? a0 : a2,2);
            const float b3 = peer((in & 2) ? a1 : a3,3);
            const float c0 = (out & 2) ? b2 : b0;
            const float c1 = (out & 2) ? b3 : b1;
            const float c2 = (out & 2) ? b0 : b2;
            const float c3 = (out & 2) ? b1 : b3;
            auto& result = dst.tiles[i][j];
            result.slot(0) = (out & 1) ? c1 : c0;
            result.slot(1) = (out & 1) ? c0 : c1;
            result.slot(2) = (out & 1) ? c3 : c2;
            result.slot(3) = (out & 1) ? c2 : c3;
            // Bound live shuffle results during large native-to-column conversions.
            if constexpr (to_col && M*N > 1024) {
                auto& f = dst.tiles[i][j];
                arch::finish_lane_fragment(f.slot(0),f.slot(1),f.slot(2),f.slot(3));
            }
        }
    return;
}
#else
using acc_layout = col_l;
#endif
} // namespace detail

__device__ inline void mma_ABt_base(rt_base<float,detail::acc_layout>& d, const rt_base<bf16,row_l>& a,
                                    const rt_base<bf16,row_l>& b, const rt_base<float,detail::acc_layout>& c) {
    // Copy BF16 bits, never convert the values to half or short.
    // Some DTK releases define a nontrivial copy ctor for __hip_bfloat162.
    arch::i16x4 av, bv;
#pragma unroll
    for (int s=0; s<4; ++s) {
        av[s] = std::bit_cast<short>(a.slot(s));
        bv[s] = std::bit_cast<short>(b.slot(s));
    }
    auto dv = arch::mmac(av, bv, std::bit_cast<arch::f32x4>(c.data));
    d.data[0] = {dv[0], dv[1]};
    d.data[1] = {dv[2], dv[3]};
    return;
}

__device__ inline void mma_ABt_base(rt_base<float,detail::acc_layout>& d, const rt_base<half,row_l>& a,
                                    const rt_base<half,row_l>& b, const rt_base<float,detail::acc_layout>& c) {
    auto dv = arch::mmac_f16(std::bit_cast<arch::f16x4>(a.data), std::bit_cast<arch::f16x4>(b.data),
                             std::bit_cast<arch::f32x4>(c.data));
    d.data[0] = {dv[0], dv[1]};
    d.data[1] = {dv[2], dv[3]};
    return;
}

namespace detail {
template<int M, int N, int K, class T>
__device__ inline void mma_accumulate(rt_fl<M,N,acc_layout>& d, const rt<T,M,K>& a,
                                     const rt<T,N,K>& bt, const rt_fl<M,N,acc_layout>& c) {
#pragma unroll
    for (int i=0; i<M/16; ++i) {
#pragma unroll
        for (int j=0; j<N/16; ++j) {
            auto& acc = d.tiles[i][j];
            mma_ABt_base(acc, a.tiles[i][0], bt.tiles[j][0], c.tiles[i][j]);
#pragma unroll
            for (int k=1; k<K/16; ++k)
                mma_ABt_base(acc, a.tiles[i][k], bt.tiles[j][k], acc);
        }
    }
    return;
}
} // namespace detail

template<int M, int N, int K, class T>
__device__ inline void mma_ABt(rt_fl<M,N,col_l>& d, const rt<T,M,K>& a,
                              const rt<T,N,K>& bt, const rt_fl<M,N,col_l>& c) {
#ifdef KITTENS_GFX936
    rt_fl<M,N,detail::mmac_native_l> native;
    detail::convert_layout(native,c);
    detail::mma_accumulate(native,a,bt,native);
    detail::convert_layout(d,native);
#else
    detail::mma_accumulate(d,a,bt,c);
#endif
    return;
}
} // namespace kittens
