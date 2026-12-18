// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops/rows.cuh"

namespace hk_ops::detail {
template<class T>
inline void normalize(tensor<T> x, tensor<T> weight, tensor<T> bias, tensor<T> out,
                      float eps, tensor<T> residual, tensor<T> out_resid, hipStream_t stream) {
    require(x.rank()>=2 && x.matches(out),"normalization expects matching rank 2 to 4");
    int d=x.cols();
    require(d%16==0 && d<=8192,"normalization D must be a multiple of 16 up to 8192");
    require(weight.rank()==1 && weight.cols()==d && (!bias || bias.matches(weight)),
            "expected weight and bias of shape [D]");
    require(std::isfinite(eps) && eps>0,"eps must be finite and positive");
    require(!residual || x.matches(residual),"residual shape mismatch");
    require(!out_resid || (residual && x.matches(out_resid)),"out_resid requires matching residual");
    bool vector=validate<T>(stream,{x,weight,bias,residual},{out,out_resid});
    row_args<T> g{x.data(),weight.data(),bias.data(),residual.data(),
                  out.data(),out_resid.data(),x.rows(),d,eps};
    auto enqueue=[&]<int P>() {
        if (d<=128) submit<false,16,8,P>(g,4,stream);
        else if (d<=512) submit<false,64,8,P>(g,4,stream);
#ifdef KITTENS_GFX936
        else if (d<=1024) submit<false,64,16,P>(g,1,stream);
        else if (d<=2048 && (P==1 || residual || !bias)) submit<false,256,8,P>(g,4,stream);
#else
        else if (d<=1024) submit<false,64,16,P>(g,4,stream);
#endif
        else if (d<=2048) submit<false,64,32,P>(g,1,stream);
        else if (d<=4096) submit<false,256,16,P>(g,4,stream);
        else submit<false,512,16,P>(g,8,stream);
        return;
    };
    if (vector) enqueue.template operator()<8>();
    else enqueue.template operator()<1>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::detail

namespace hk_ops::rmsnorm {
template<class T>
inline void launch(tensor<T> x, tensor<T> weight, tensor<T> out, float eps=1e-5f,
                   tensor<T> residual={}, tensor<T> out_resid={}, hipStream_t stream=nullptr) {
    detail::normalize<T>(x,weight,{},out,eps,residual,out_resid,stream);
    return;
}
} // namespace hk_ops::rmsnorm

namespace hk_ops::layernorm {
template<class T>
inline void launch(tensor<T> x, tensor<T> weight, tensor<T> bias, tensor<T> out,
                   float eps=1e-5f, tensor<T> residual={}, tensor<T> out_resid={},
                   hipStream_t stream=nullptr) {
    detail::require(bool(bias),"layernorm requires bias");
    detail::normalize(x,weight,bias,out,eps,residual,out_resid,stream);
    return;
}
} // namespace hk_ops::layernorm
