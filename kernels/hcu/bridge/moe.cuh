// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tensor.cuh"
#include "kernels/hcu/moe/kernel.cuh"
#ifdef KITTENS_GFX938
#include "kernels/hcu/moe/fp8.cuh"
#endif

namespace hk_bridge {
namespace detail {
struct experts : scope {
    hk_moe::detail::launch_context launch;
    experts(context c,const tensor& input):scope(c,input),
        launch{c.stream,c.trusted_device_pointers ? device : -1} {}
    template<class T> hk_moe::view<T> v(const tensor& x) const {
        return x.as<T,hk_moe::view>(device);
    }
};
} // namespace detail

template<class T> inline void topk(context c,const tensor& logits,const tensor& ids,
        const tensor& weights,hk_moe::routing mode=hk_moe::routing::softmax,
        bool renormalize=false,float factor=1.f,const tensor& bias={}) {
    detail::experts a(c,logits);
    hk_moe::detail::launch_topk(a.v<T>(logits),a.v<int>(ids),a.v<float>(weights),
                               {mode,renormalize,factor,a.v<float>(bias)},a.launch);
    return;
}

template<hk_moe::detail::payload T>
inline void permute(context c,const tensor& hidden,const tensor& ids,const tensor& sorted,
                    const tensor& offsets,const tensor& map) {
    detail::experts a(c,hidden);
    hk_moe::detail::launch_permute(a.v<T>(hidden),a.v<int>(ids),a.v<T>(sorted),
                                   a.v<int>(offsets),a.v<int>(map),a.launch);
    return;
}

template<hk_moe::detail::payload T,hk_moe::detail::narrow D>
requires (sizeof(T)==1 || std::same_as<T,D>)
inline void grouped_gemm(context c,const tensor& x,const tensor& w,const tensor& offsets,
        const tensor& out,bool swiglu=false,hk_moe::scaling mode=hk_moe::scaling::none,
        const tensor& sx={},const tensor& sw={},bool column_a=false) {
    detail::experts a(c,x);
    hk_moe::scales sc{a.v<float>(sx),a.v<float>(sw),mode,column_a};
    hk_moe::detail::launch_product(a.v<T>(x),a.v<T>(w),a.v<int>(offsets),a.v<D>(out),
                                   sc,swiglu,a.launch);
    return;
}

template<hk_moe::detail::narrow T>
inline void unpermute(context c,const tensor& experts,const tensor& map,const tensor& weights,
                      const tensor& out) {
    detail::experts a(c,experts);
    hk_moe::detail::launch_unpermute(a.v<T>(experts),a.v<int>(map),a.v<float>(weights),a.v<T>(out),a.launch);
    return;
}
} // namespace hk_bridge
