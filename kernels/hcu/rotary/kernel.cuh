// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops/tensor.cuh"

namespace hk_ops::detail {
// Assign consecutive groups of packets to consecutive rows. Tail packets are
// copied as raw bytes so even signaling NaNs retain their original payload.
template<class T, int P>
__global__ void rotary(const T* x, const T* cos, const T* sin, T* out,
                       int rows, int n, int d, int h) {
    size_t idx = (size_t(blockIdx.x)*blockDim.x+threadIdx.x)*P;
    if (idx>=size_t(rows)*(d-h)) return;
    if (idx>=size_t(rows)*h) {
        size_t tail=idx-size_t(rows)*h;
        unsigned row=tail/(d-2*h);
        size_t p=tail+size_t(row+1)*(2*h);
        __builtin_memcpy(__builtin_assume_aligned(out+p,P*sizeof(T)),
                         __builtin_assume_aligned(x+p,P*sizeof(T)),P*sizeof(T));
        return;
    }
    unsigned row=idx/h;
    size_t base=idx+size_t(row)*(d-h);
    size_t pos=idx-size_t(row/n)*n*h;
    packet<T,P> a,b,c,s,u,v;
    a.read(x+base);
    b.read(x+base+h);
    c.read(cos+pos);
    s.read(sin+pos);
#pragma unroll
    for (int i=0; i<P; ++i) {
        u.set(i,a.get(i)*c.get(i)-b.get(i)*s.get(i));
        v.set(i,b.get(i)*c.get(i)+a.get(i)*s.get(i));
    }
    u.write(out+base);
    v.write(out+base+h);
    return;
}
} // namespace hk_ops::detail

namespace hk_ops::rotary {
template<class T>
inline void launch(tensor<T> x, tensor<T> cos, tensor<T> sin, tensor<T> out,
                   hipStream_t stream=nullptr) {
    using detail::require;
    require(x.rank()==4 && x.matches(out),"expected matching [B,H,N,D]");
    require(x.cols()%16==0 && x.cols()<=256,"rotary D must be a multiple of 16 up to 256");
    int n=x.dim(2), h=cos.cols(), d=x.cols();
    require(cos.rank()==2 && cos.matches(sin) && cos.rows()>=n && h<=d/2,
            "expected matching [N_cs,HalfD] tables with N_cs >= N and 2*HalfD <= D");
    bool vector=h%8==0;
    vector &= detail::validate<T>(stream,{x,cos,sin},{out});
    auto enqueue=[&]<int P>(int threads) {
        size_t count=size_t(x.rows())*((d-h)/P);
        size_t blocks=(count+threads-1)/threads;
        require(blocks<=INT_MAX,"rotary grid too large");
        detail::rotary<T,P><<<unsigned(blocks),threads,0,stream>>>(
            x.data(),cos.data(),sin.data(),out.data(),x.rows(),n,d,h);
        return;
    };
#ifdef KITTENS_GFX936
    constexpr int threads=std::is_same_v<T,kittens::bf16> ? 64 : 256;
#else
    constexpr int threads=256;
#endif
    if (vector) enqueue.template operator()<8>(threads);
    else enqueue.template operator()<1>(256);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::rotary
