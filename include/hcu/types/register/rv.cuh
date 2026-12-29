// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../layout.cuh"

namespace kittens {
namespace ducks::rv {
struct identifier {};
template<class V> concept all = std::is_same_v<typename V::identifier,identifier>;
template<class V> concept naive_layout = all<V> && V::is_naive;
template<class V> concept ortho_layout = all<V> && V::is_ortho;
template<class V> concept align_layout = all<V> && V::is_align;
template<class V> concept tile_layout = align_layout<V> || ortho_layout<V>;
} // namespace ducks::rv

template<class Value, int Length, ducks::rv_layout::all Layout = naive_l>
struct rv {
    using identifier = ducks::rv::identifier;
    using T = Value;
    using T2 = typename base_types::packing<T>::packed_type;
    using layout = Layout;
    static_assert(integer_value<T> || std::is_same_v<T,float> || std::is_same_v<T,bf16> || std::is_same_v<T,half>);
    static_assert(Length>0 && Length%16==0, "Invalid vector length");
    static constexpr bool is_naive = std::is_same_v<Layout,naive_l>;
    static constexpr bool is_ortho = std::is_same_v<Layout,ortho_l>;
    static constexpr bool is_align = std::is_same_v<Layout,align_l>;
    static constexpr int length = Length, tiles = Length/16;
    static constexpr int outer_dim = is_naive ? (tiles+3)/4 : tiles;
    static constexpr int inner_dim = is_align ? 2 : 1, slots = is_align ? 4 : 1;
    using dtype = std::conditional_t<is_align,T2,T>;
    dtype data[outer_dim][inner_dim];
    __device__ dtype* operator[](int i) { return data[i]; }
    __device__ const dtype* operator[](int i) const { return data[i]; }
    __device__ dtype& operator[](int2 i) { return data[i.x][i.y]; }
    __device__ const dtype& operator[](int2 i) const { return data[i.x][i.y]; }

    __device__ static int index(int i, int s=0) {
        if constexpr (is_naive) return 64*i+laneid();
        if constexpr (is_ortho) return 16*i+laneid()%16;
        return 16*i+4*(laneid()/16)+s;
    }
    __device__ static bool writer() {
        if constexpr (is_naive) return true;
        return is_ortho ? laneid()<16 : laneid()%16==0;
    }
    __device__ T& slot(int i, int s=0) {
        if constexpr (is_align) return (s&1) ? data[i][s/2].y : data[i][s/2].x;
        else return data[i][0];
    }
    __device__ T slot(int i, int s=0) const {
        if constexpr (is_align) return (s&1) ? data[i][s/2].y : data[i][s/2].x;
        else return data[i][0];
    }
};

template<int N, class L=naive_l> using rv_fl = rv<float,N,L>;
template<int N, class L=naive_l> using rv_bf = rv<bf16,N,L>;
template<int N, class L=naive_l> using rv_hf = rv<half,N,L>;
template<class T, int N> using rv_naive = rv<T,N,naive_l>;
} // namespace kittens
