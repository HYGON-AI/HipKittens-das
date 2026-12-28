// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops_bwd/common.cuh"

namespace hk_ops::backward {
namespace impl {
template<class T, int H, int I, int P>
__global__ __launch_bounds__(256) void soft_grad(const T* dy, const T* y, T* dx, int rows, int d) {
    int team=threadIdx.x/H, t=threadIdx.x%H;
    unsigned row=blockIdx.x*(256/H)+team;
    bool active=row<unsigned(rows);
    if constexpr (H<=64) if (!active) return;
    size_t base=size_t(row)*d;
    float a[I],b[I],dot=0;
#pragma unroll
    for (int k=0; k<I; k+=P) {
        int j=k*H+t*P;
        packet<T,P> u{},v{};
        if (active && j<d) {
            u.read(y+base+j);
            v.read(dy+base+j);
        }
#pragma unroll
        for (int i=0; i<P; ++i) {
            a[k+i]=u.get(i);
            b[k+i]=v.get(i);
            dot=fmaf(a[k+i],b[k+i],dot);
        }
    }
    dot=wave_sum<H>(dot);
    if constexpr (H>64) {
        __shared__ float sm[4];
        if ((t&63)==0) sm[threadIdx.x/64]=dot;
        __syncthreads();
        if (!active) return;
        dot=sm[team*(H/64)];
#pragma unroll
        for (int w=1; w<H/64; ++w) dot+=sm[team*(H/64)+w];
    }
    if (!__builtin_isfinite(dot)) {
        for (int j=t; j<d; j+=H)
            dx[base+j]=kittens::base_types::convertor<T,float>::convert(__builtin_nanf(""));
        return;
    }
#pragma unroll
    for (int k=0; k<I; k+=P) {
        int j=k*H+t*P;
        float z[P];
#pragma unroll
        for (int i=0; i<P; ++i) z[i]=a[k+i]*(b[k+i]-dot);
        if (j<d) store(dx+base+j,z);
    }
    return;
}
} // namespace impl

template<impl::activation T>
inline void softmax(tensor<T> dout, tensor<T> y, tensor<T> dx, hipStream_t stream=nullptr) {
    int d=y.cols(), rows=y.rows();
    impl::require(y.rank()>=2 && y.matches(dout) && y.matches(dx),"expected matching row tensors");
    impl::require(d%16==0 && d<=4096,"invalid softmax width");
    bool aligned=detail::validate<T>(stream,{dout,y},{dx});
    auto issue=[&]<int H,int I,int P=8>() {
        unsigned blocks=1+(rows-1)/(256/H);
        impl::soft_grad<T,H,I,P><<<blocks,256,0,stream>>>(dout.data(),y.data(),dx.data(),rows,d);
        return;
    };
    if (!aligned) issue.template operator()<256,16,1>();
    else if (d<=128) issue.template operator()<16,8>();
    else if (d<=512) issue.template operator()<64,8>();
    else if (d<=1024) issue.template operator()<64,16>();
#ifdef KITTENS_GFX938
    else if (d<=2048) issue.template operator()<128,16>();
#endif
    else issue.template operator()<256,16>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::backward
