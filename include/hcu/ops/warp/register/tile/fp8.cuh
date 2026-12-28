// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "conversions.cuh"
namespace kittens {
namespace detail {
// Return the fragment with the given 16-element outer index and K block.
template<class R>
__device__ inline auto& fp8_block(R& x, int outer, int k) {
    if constexpr (std::is_same_v<typename R::layout,row_l>) return x.tiles[outer][k];
    else return x.tiles[k][outer];
}

template<byte_value T, bool Sat>
__device__ inline T encode_byte(float f) {
#ifdef KITTENS_GFX938
    if constexpr (fp8_value<T>) return arch::encode_fp8<T,Sat>(f);
#endif
    return base_types::convertor<T,float>::convert(f);
}

// One 8-byte lane spans half of a 16-wide fragment. Moving between
// fragment sizes changes which quadrant owns each group of four values.
template<bool Sat, byte_value T, class S>
__device__ inline uint32_t pack_four(const S& src) {
    uint32_t word = 0;
#pragma unroll
    for (int i=0; i<4; ++i) {
        float f = base_types::convertor<float,typename S::T>::convert(src.slot(i));
        word |= uint32_t(std::bit_cast<uint8_t>(encode_byte<T,Sat>(f))) << (8*i);
    }
    return word;
}

template<byte_value T, class D>
__device__ inline void unpack_four(D& dst, uint32_t word) {
#pragma unroll
    for (int i=0; i<4; ++i)
        dst.slot(i) = base_types::convertor<typename D::T,T>::convert(std::bit_cast<T>(uint8_t(word >> (8*i))));
    return;
}

template<bool Sat, class D, class S>
__device__ inline void fp8_copy(D& dst, const S& src) {
    using X = typename D::T;
    using Y = typename S::T;
    static_assert(D::rows==S::rows && D::cols==S::cols &&
                  std::is_same_v<typename D::layout,typename S::layout>);
    constexpr bool row = std::is_same_v<typename D::layout,row_l>;
    const int r = laneid()%16, q = laneid()/16;
#pragma unroll
    for (int i=0; i<(row ? D::rows : D::cols)/16; ++i)
#pragma unroll
        for (int k=0; k<(row ? D::cols : D::rows)/32; ++k) {
            if constexpr (byte_value<X> && byte_value<Y>) {
                auto& d = fp8_block(dst,i,k);
                const auto& s = fp8_block(src,i,k);
                if constexpr (std::is_same_v<X,Y>) d = s;
                else {
#pragma unroll
                    for (int j=0; j<8; ++j)
                        d.slot(j) = encode_byte<X,Sat>(base_types::convertor<float,Y>::convert(s.slot(j)));
                }
            } else if constexpr (byte_value<X>) {
                auto& d = fp8_block(dst,i,k);
                uint32_t words[2];
                const auto a = pack_four<Sat,X>(fp8_block(src,i,2*k));
                const auto b = pack_four<Sat,X>(fp8_block(src,i,2*k+1));
#pragma unroll
                for (int p=0; p<2; ++p) {
                    int from = r+16*(2*(q%2)+((q/2)^p));
                    words[p] = arch::shuffle_word(((q%2)^p) ? b : a,from);
                }
                d.data[0] = std::bit_cast<typename D::dtype>(q<2 ? words[0] : words[1]);
                d.data[1] = std::bit_cast<typename D::dtype>(q<2 ? words[1] : words[0]);
            } else {
                const auto& s = fp8_block(src,i,k);
                uint32_t words[2];
#pragma unroll
                for (int p=0; p<2; ++p) {
                    int from = r+16*(2*((q%2)^p)+q/2);
                    auto word = std::bit_cast<uint32_t>(((q/2)^p) ? s.data[1] : s.data[0]);
                    words[p] = arch::shuffle_word(word,from);
                }
                unpack_four<Y>(fp8_block(dst,i,2*k),q%2 ? words[1] : words[0]);
                unpack_four<Y>(fp8_block(dst,i,2*k+1),q%2 ? words[0] : words[1]);
            }
        }
    return;
}
} // namespace detail

template<class D, class S>
requires (byte_value<typename detail::reg<D>::T> || byte_value<typename S::T>) &&
         requires(D& d,const S& s) { d.tiles[0][0]; s.tiles[0][0]; }
__device__ inline void copy(D&& dst, const S& src) {
    detail::fp8_copy<true>(dst,src);
    return;
}
template<class D, class S>
requires fp8_value<typename detail::reg<D>::T> &&
         requires(D& d,const S& s) { d.tiles[0][0]; s.tiles[0][0]; }
__device__ inline void copy_nonsat(D&& dst, const S& src) {
    detail::fp8_copy<false>(dst,src);
    return;
}

// A 32x32 square contains two fragments in either layout. Each pass
// exchanges one byte without ever interpreting its floating-point value.
template<byte_value T, int R, int C, class L>
__device__ inline void swap_layout(rt<T,R,C,detail::opposite<L>>& dst, const rt<T,R,C,L>& src) {
    static_assert(R%32==0 && C%32==0, "Byte layout exchange requires multiples of 32");
    const int r = laneid()%16, q = laneid()/16;
    constexpr bool row = std::is_same_v<L,row_l>;
#pragma unroll
    for (int i=0; i<(row ? R : C)/32; ++i)
#pragma unroll
        for (int j=0; j<(row ? C : R)/32; ++j) {
            uint64_t out[2] = {};
            const auto a = std::bit_cast<uint64_t>(detail::fp8_block(src,2*i,j));
            const auto b = std::bit_cast<uint64_t>(detail::fp8_block(src,2*i+1,j));
#pragma unroll
            for (int h=0; h<2; ++h) {
                const int part = (q/2)^h;
                uint64_t x = part ? b : a, word = 0;
#pragma unroll
                for (int p=0; p<8; ++p) {
                    int s = (r%8)^p;
                    int from = 16*(2*part+r/8)+8*(q%2)+s;
                    auto value = arch::shuffle_word(uint8_t(x>>(8*s)),from);
                    word |= uint64_t(value)<<(8*s);
                }
                out[h] = word;
            }
            using F = rt_base<T,detail::opposite<L>>;
            detail::fp8_block(dst,2*j,i) = std::bit_cast<F>(q<2 ? out[0] : out[1]);
            detail::fp8_block(dst,2*j+1,i) = std::bit_cast<F>(q<2 ? out[1] : out[0]);
        }
    return;
}

template<byte_value T, int R, int C, class L>
__device__ inline void transpose_sep(rt<T,C,R,L>& dst, const rt<T,R,C,L>& src) {
    static_assert(R%32==0 && C%32==0, "Byte transpose_sep requires multiples of 32");
    rt<T,C,R,detail::opposite<L>> tmp;
    transpose(tmp,src);
    swap_layout(dst,tmp);
    return;
}
template<byte_value T, int R, int C, class L>
__device__ inline auto& transpose_inplace(rt<T,R,C,L>& tile) {
    static_assert(R==C && R%32==0, "Byte in-place transpose requires a square multiple of 32");
    rt<T,R,C,L> tmp;
    transpose_sep(tmp,tile);
    tile = tmp;
    return tile;
}
} // namespace kittens
