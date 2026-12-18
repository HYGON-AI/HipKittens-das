// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops/rows.cuh"

namespace hk_ops::softmax {
template<class T>
inline void launch(tensor<T> x, tensor<T> out, hipStream_t stream=nullptr) {
    detail::require(x.rank()>=2 && x.matches(out),"softmax expects matching rank 2 to 4");
    int d=x.cols();
    detail::require(d%16==0 && d<=4096,"softmax D must be a multiple of 16 up to 4096");
    bool vector=detail::validate<T>(stream,{x},{out});
    detail::row_args<T> g{x.data(),nullptr,nullptr,nullptr,out.data(),nullptr,x.rows(),d,0};
    auto enqueue=[&]<int P>() {
        using detail::submit;
        if (d<=128) submit<true,16,8,P>(g,4,stream);
        else if (d<=512) submit<true,64,8,P>(g,4,stream);
        else if (d<=1024) submit<true,64,16,P>(g,1,stream);
        else if (d<=2048) submit<true,64,32,P>(g,1,stream);
        else if constexpr (P==8) submit<true,64,64,P>(g,1,stream);
        else submit<true,256,16,P>(g,4,stream);
        return;
    };
    if (vector) enqueue.template operator()<8>();
    else enqueue.template operator()<1>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::softmax
