// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tensor.cuh"
#include "kernels/hcu/train/loss.cuh"
#ifdef KITTENS_GFX938
#include "kernels/hcu/train/fp8.cuh"
#endif

namespace hk_bridge {
namespace detail {
struct training : scope {
    hk_train::detail::launch_context launch;
    training(context c,const tensor& input):scope(c,input),
        launch{c.stream,c.trusted_device_pointers ? device : -1} {}
    template<class T> hk_train::view<T> v(const tensor& x) const {
        return x.as<T,hk_train::view>(device);
    }
    template<class T> hk_train::view<T> matrix(const tensor& x) const {
        return x.as<T,hk_train::view,true>(device);
    }
};
} // namespace detail

template<hk_train::detail::real T,hk_train::detail::label I>
inline void cross_entropy(context c,const tensor& x,const tensor& labels,const tensor& loss,
                          const tensor& lse,hk_train::options opt={}) {
    detail::training a(c,x);
    hk_train::detail::loss_op(a.matrix<T>(x),a.v<I>(labels),a.v<float>(loss),a.v<float>(lse),
                              {},opt,a.launch);
    return;
}

template<hk_train::detail::real T,hk_train::detail::label I>
inline void cross_entropy_backward(context c,const tensor& grad,const tensor& x,
        const tensor& labels,const tensor& lse,const tensor& dx,hk_train::options opt={}) {
    detail::require(bool(dx),"missing gradient output");
    detail::training a(c,x);
    hk_train::detail::loss_op(a.matrix<T>(x),a.v<I>(labels),a.v<float>(grad),
                              a.v<float>(lse),a.matrix<T>(dx),opt,a.launch);
    return;
}

#ifdef KITTENS_GFX938
template<hk_train::detail::narrow T,kittens::fp8_value F>
inline void quantize_transpose_fp8(context c,const tensor& x,const tensor& y,const tensor& yt,
        const tensor& sy,const tensor& st,hk_train::scaling mode=hk_train::scaling::block128,
        const tensor& known={}) {
    detail::training a(c,x);
    hk_train::detail::quantize(a.v<T>(x),a.v<F>(y),a.v<F>(yt),a.v<float>(sy),a.v<float>(st),
                               mode,a.v<float>(known),a.launch);
    return;
}
#endif
} // namespace hk_bridge
