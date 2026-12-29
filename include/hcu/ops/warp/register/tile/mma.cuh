// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../../../types/register/rt.cuh"
#include "../../../../arch/integer.cuh"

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

template<class LA, class LB>
__device__ inline void mma_ABt_base(rt_base<float,detail::acc_layout>& d, const rt_base<bf16,LA>& a,
                                    const rt_base<bf16,LB>& b, const rt_base<float,detail::acc_layout>& c) {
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

template<class LA, class LB>
__device__ inline void mma_ABt_base(rt_base<float,detail::acc_layout>& d, const rt_base<half,LA>& a,
                                    const rt_base<half,LB>& b, const rt_base<float,detail::acc_layout>& c) {
    auto dv = arch::mmac_f16(std::bit_cast<arch::f16x4>(a.data), std::bit_cast<arch::f16x4>(b.data),
                             std::bit_cast<arch::f32x4>(c.data));
    d.data[0] = {dv[0], dv[1]};
    d.data[1] = {dv[2], dv[3]};
    return;
}

#ifdef KITTENS_GFX938
template<fp8_value A, fp8_value B, class LA, class LB>
__device__ inline void mma_ABt_base(rt_base<float,col_l>& d, const rt_base<A,LA>& a,
                                    const rt_base<B,LB>& b, const rt_base<float,col_l>& c) {
    auto v = arch::mmac_fp8<A,B>(std::bit_cast<arch::i32x2>(a.data),
                                std::bit_cast<arch::i32x2>(b.data),
                                std::bit_cast<arch::f32x4>(c.data));
    d.data[0] = {v[0],v[1]};
    d.data[1] = {v[2],v[3]};
    return;
}
#endif

namespace detail {
// A column-layout fragment and the row-layout fragment of its transpose
// have identical lane slots. Only the outer grid indices change.
template<class A>
__device__ inline const auto& operand(const A& a, int outer, int k) {
    if constexpr (std::is_same_v<typename A::layout,row_l>) return a.tiles[outer][k];
    else return a.tiles[k][outer];
}

template<class A>
inline constexpr bool row_operand = std::is_same_v<typename A::layout,row_l>;

template<class A>
inline constexpr int inner_dim = row_operand<A> ? A::cols : A::rows;

template<class A, class B, int M, int N, class LA, class LB>
concept mma_inputs = std::is_same_v<typename A::layout,LA> && std::is_same_v<typename B::layout,LB> &&
    ((std::is_same_v<typename A::T,typename B::T> &&
      (std::is_same_v<typename A::T,bf16> || std::is_same_v<typename A::T,half>)) ||
     (fp8_value<typename A::T> && fp8_value<typename B::T> && inner_dim<A>%32==0)) &&
    (row_operand<A> ? A::rows : A::cols)==M && (row_operand<B> ? B::rows : B::cols)==N &&
    inner_dim<A> == inner_dim<B>;

template<int M, int N, class A, class B>
__device__ inline void accumulate_tiles(rt_fl<M,N,acc_layout>& d, const A& a, const B& b,
                                        const rt_fl<M,N,acc_layout>& c) {
#pragma unroll
    for (int i=0; i<M/16; ++i) {
#pragma unroll
        for (int j=0; j<N/16; ++j) {
            auto& acc = d.tiles[i][j];
            mma_ABt_base(acc,operand(a,i,0),operand(b,j,0),c.tiles[i][j]);
#pragma unroll
            for (int k=1; k<inner_dim<A>/(fp8_value<typename A::T> ? 32 : 16); ++k)
                mma_ABt_base(acc,operand(a,i,k),operand(b,j,k),acc);
        }
    }
    return;
}

template<int M, int N, class A, class B>
requires mma_inputs<A,B,M,N,row_l,col_l>
__device__ inline void mma_accumulate_AB(rt_fl<M,N,acc_layout>& d, const A& a, const B& b,
                                         const rt_fl<M,N,acc_layout>& c) {
    accumulate_tiles(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires mma_inputs<A,B,M,N,row_l,row_l>
__device__ inline void mma_accumulate_ABt(rt_fl<M,N,acc_layout>& d, const A& a, const B& b,
                                         const rt_fl<M,N,acc_layout>& c) {
    accumulate_tiles(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires mma_inputs<A,B,M,N,col_l,col_l>
__device__ inline void mma_accumulate_AtB(rt_fl<M,N,acc_layout>& d, const A& a, const B& b,
                                         const rt_fl<M,N,acc_layout>& c) {
    accumulate_tiles(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires mma_inputs<A,B,M,N,col_l,row_l>
__device__ inline void mma_accumulate_AtBt(rt_fl<M,N,acc_layout>& d, const A& a, const B& b,
                                         const rt_fl<M,N,acc_layout>& c) {
    accumulate_tiles(d,a,b,c);
    return;
}

// Existing GEMM pipelines call this with the native accumulator.
template<int M, int N, int K, class T>
__device__ inline void mma_accumulate(rt_fl<M,N,acc_layout>& d, const rt<T,M,K>& a,
                                     const rt<T,N,K>& bt, const rt_fl<M,N,acc_layout>& c) {
    mma_accumulate_ABt(d,a,bt,c);
    return;
}

template<int M, int N, class A, class B>
__device__ inline void matrix_multiply(rt_fl<M,N,col_l>& d, const A& a, const B& b,
                                       const rt_fl<M,N,col_l>& c) {
#ifdef KITTENS_GFX936
    rt_fl<M,N,mmac_native_l> native;
    convert_layout(native,c);
    auto& result = native;
    const auto& initial = native;
#else
    auto& result = d;
    const auto& initial = c;
#endif
    if constexpr (row_operand<A> && row_operand<B>) mma_accumulate_ABt(result,a,b,initial);
    else if constexpr (row_operand<A>) mma_accumulate_AB(result,a,b,initial);
    else if constexpr (row_operand<B>) mma_accumulate_AtBt(result,a,b,initial);
    else mma_accumulate_AtB(result,a,b,initial);
#ifdef KITTENS_GFX936
    convert_layout(d,native);
#endif
    return;
}
} // namespace detail

template<int M, int N, class A, class B>
requires detail::mma_inputs<A,B,M,N,row_l,col_l>
__device__ inline void mma_AB(rt_fl<M,N,col_l>& d, const A& a, const B& b,
                              const rt_fl<M,N,col_l>& c) {
    detail::matrix_multiply(d,a,b,c);
    return;
}

// Preserve explicit mma_ABt<M,N,K,T> calls in addition to row views.
template<int M, int N, int K, class T>
requires (std::is_same_v<T,bf16> || std::is_same_v<T,half>)
__device__ inline void mma_ABt(rt_fl<M,N,col_l>& d, const rt<T,M,K>& a,
                              const rt<T,N,K>& bt, const rt_fl<M,N,col_l>& c) {
    detail::matrix_multiply(d,a,bt,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::mma_inputs<A,B,M,N,row_l,row_l>
__device__ inline void mma_ABt(rt_fl<M,N,col_l>& d, const A& a, const B& b,
                              const rt_fl<M,N,col_l>& c) {
    detail::matrix_multiply(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::mma_inputs<A,B,M,N,col_l,col_l>
__device__ inline void mma_AtB(rt_fl<M,N,col_l>& d, const A& a, const B& b,
                              const rt_fl<M,N,col_l>& c) {
    detail::matrix_multiply(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::mma_inputs<A,B,M,N,col_l,row_l>
__device__ inline void mma_AtBt(rt_fl<M,N,col_l>& d, const A& a, const B& b,
                              const rt_fl<M,N,col_l>& c) {
    detail::matrix_multiply(d,a,b,c);
    return;
}

namespace detail {
#ifdef KITTENS_GFX936
// Keep all 32 bits of the accumulator throughout the four XOR passes.
template<int M, int N, class To, class From>
__device__ inline void convert_layout(rt_int32<M,N,To>& dst, const rt_int32<M,N,From>& src) {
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
            const int x0 = f0.slot(0), x1 = f0.slot(1), x2 = f0.slot(2), x3 = f0.slot(3);
            const int a0 = (in & 1) ? x1 : x0;
            const int a1 = (in & 1) ? x0 : x1;
            const int a2 = (in & 1) ? x3 : x2;
            const int a3 = (in & 1) ? x2 : x3;
            auto peer = [&](int v, int p) {
                const int from = to_col ? (d0<<4) | (d2<<2) | (d1^p)
                                        : (d1<<4) | ((d0^p)<<2) | d2;
                return __shfl(v,from,64);
            };
            const int b0 = peer((in & 2) ? a2 : a0,0);
            const int b1 = peer((in & 2) ? a3 : a1,1);
            const int b2 = peer((in & 2) ? a0 : a2,2);
            const int b3 = peer((in & 2) ? a1 : a3,3);
            const int c0 = (out & 2) ? b2 : b0;
            const int c1 = (out & 2) ? b3 : b1;
            const int c2 = (out & 2) ? b0 : b2;
            const int c3 = (out & 2) ? b1 : b3;
            auto& result = dst.tiles[i][j];
            result.slot(0) = (out & 1) ? c1 : c0;
            result.slot(1) = (out & 1) ? c0 : c1;
            result.slot(2) = (out & 1) ? c3 : c2;
            result.slot(3) = (out & 1) ? c2 : c3;
        }
    return;
}
#endif

template<class A, class B, int M, int N, class LA, class LB>
concept integer_inputs = integer_byte<typename A::T> && std::is_same_v<typename A::T,typename B::T> &&
    std::is_same_v<typename A::layout,LA> && std::is_same_v<typename B::layout,LB> &&
    (row_operand<A> ? A::rows : A::cols)==M && (row_operand<B> ? B::rows : B::cols)==N &&
    inner_dim<A> == inner_dim<B> && inner_dim<A>%32==0;

template<int M, int N, class A, class B>
__device__ inline void integer_accumulate(rt_int32<M,N,acc_layout>& d, const A& a, const B& b,
                                          const rt_int32<M,N,acc_layout>& c) {
#pragma unroll
    for (int i=0; i<M/16; ++i)
#pragma unroll
        for (int j=0; j<N/16; ++j) {
            auto v = std::bit_cast<arch::accum_quad>(c.tiles[i][j].data);
#pragma unroll
            for (int k=0; k<inner_dim<A>/32; ++k)
                v = arch::mmac_integer<typename A::T>(
                    std::bit_cast<arch::byte_pair>(operand(a,i,k).data),
                    std::bit_cast<arch::byte_pair>(operand(b,j,k).data),v);
            d.tiles[i][j].data[0] = {v[0],v[1]};
            d.tiles[i][j].data[1] = {v[2],v[3]};
        }
    return;
}

template<int M, int N, class A, class B>
__device__ inline void integer_product(rt_int32<M,N,col_l>& d, const A& a, const B& b,
                                       const rt_int32<M,N,col_l>& c) {
#ifdef KITTENS_GFX936
    rt_int32<M,N,mmac_native_l> x;
    convert_layout(x,c);
    integer_accumulate(x,a,b,x);
    convert_layout(d,x);
#else
    integer_accumulate(d,a,b,c);
#endif
    return;
}
} // namespace detail

template<int M, int N, class A, class B>
requires detail::integer_inputs<A,B,M,N,row_l,col_l>
__device__ inline void mma_AB(rt_int32<M,N,col_l>& d, const A& a, const B& b,
                              const rt_int32<M,N,col_l>& c) {
    detail::integer_product(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::integer_inputs<A,B,M,N,row_l,row_l>
__device__ inline void mma_ABt(rt_int32<M,N,col_l>& d, const A& a, const B& b,
                              const rt_int32<M,N,col_l>& c) {
    detail::integer_product(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::integer_inputs<A,B,M,N,col_l,col_l>
__device__ inline void mma_AtB(rt_int32<M,N,col_l>& d, const A& a, const B& b,
                              const rt_int32<M,N,col_l>& c) {
    detail::integer_product(d,a,b,c);
    return;
}

template<int M, int N, class A, class B>
requires detail::integer_inputs<A,B,M,N,col_l,row_l>
__device__ inline void mma_AtBt(rt_int32<M,N,col_l>& d, const A& a, const B& b,
                              const rt_int32<M,N,col_l>& c) {
    detail::integer_product(d,a,b,c);
    return;
}
} // namespace kittens
