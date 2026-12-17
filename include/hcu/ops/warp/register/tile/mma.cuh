// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rt.cuh"

namespace kittens {
namespace detail {
#ifdef KITTENS_GFX936
using acc_layout = mmac_native_l;

// Each destination slot identifies (m,n) in a 16x16 fragment. Fetch all
// four source slots collectively before selecting a lane-dependent slot.
template<int M, int N, class To, class From>
__device__ inline void convert_layout(rt_fl<M,N,To>& dst, const rt_fl<M,N,From>& src) {
    constexpr bool to_col = std::is_same_v<To,col_l> && std::is_same_v<From,mmac_native_l>;
    static_assert(to_col || (std::is_same_v<To,mmac_native_l> && std::is_same_v<From,col_l>));
    const int r = laneid()%16, q = laneid()/16;
#pragma unroll
    for (int i=0; i<M/16; ++i)
#pragma unroll
        for (int j=0; j<N/16; ++j) {
#pragma unroll
            for (int s=0; s<4; ++s) {
                const int m = to_col ? 4*q+s : r;
                const int n = to_col ? r : 4*s+q;
                const int lane = to_col ? m+16*(n%4) : n+16*(m/4);
                const int slot = to_col ? n/4 : m%4;
                float value = 0;
#pragma unroll
                for (int k=0; k<4; ++k) {
                    float peer = arch::from_lane(src.tiles[i][j].slot(k),lane);
                    if (slot==k) value = peer;
                }
                dst.tiles[i][j].slot(s) = value;
            }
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

namespace detail {
template<int M, int N, int K>
__device__ inline void mma_accumulate(rt_fl<M,N,acc_layout>& d, const rt_bf<M,K>& a,
                                     const rt_bf<N,K>& bt, const rt_fl<M,N,acc_layout>& c) {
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

template<int M, int N, int K>
__device__ inline void mma_ABt(rt_fl<M,N,col_l>& d, const rt_bf<M,K>& a,
                              const rt_bf<N,K>& bt, const rt_fl<M,N,col_l>& c) {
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
