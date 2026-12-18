// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tensor.cuh"

namespace hk_ops::detail {
template<class T>
struct row_args {
    const T *x, *weight, *bias, *residual;
    T *out, *out_resid;
    int rows, d;
    float eps;
};

// 16 lanes share a DPP row. A whole wave uses the register-vector reduction.
// Larger teams publish a single partial per wave and merge in fixed order.
template<int Threads, class Op, class V>
__device__ inline float combine(const V& v, sv_fl<16>& partial) {
    if constexpr (Threads==16) {
        float r = v.slot(0);
#pragma unroll
        for (int i=1; i<V::outer_dim; ++i) r=Op::eval(r,v.slot(i));
        return kittens::detail::reduce16<Op>(r);
    } else {
        float r = kittens::detail::vector_reduce<Op>(v);
        if constexpr (Threads>64) {
            if (laneid()==0) partial[warpid()]=r;
            __syncthreads();
            r=partial[0];
#pragma unroll
            for (int i=1; i<Threads/64; ++i) r=Op::eval(r,partial[i]);
            __syncthreads();
        }
        return r;
    }
}

template<class T, bool Soft, int Threads, int I, int P>
__global__ __launch_bounds__(Threads>256 ? Threads : 256) void rows_kernel(row_args<T> g) {
    static_assert(I%P==0 && (Threads==16 || Threads==64 || Threads==256 || Threads==512));
    // Each multi-wave CTA owns exactly one row. No partial CTA reaches a barrier.
    __shared__ sv_fl<16> partial;
    unsigned row = blockIdx.x*(blockDim.x/Threads)+threadIdx.x/Threads;
    if (row>=unsigned(g.rows)) return;
    size_t offset = size_t(row)*g.d;
    rv_fl<64*I> a;
#pragma unroll
    for (int k=0; k<I/P; ++k) {
        int j = (k*Threads+threadIdx.x%Threads)*P;
        packet<T,P> x,r;
        if (j<g.d) {
            x.read(g.x+offset+j);
            if (!Soft && g.residual) {
                // Normalize the same rounded sum even when the extra output is omitted.
                r.read(g.residual+offset+j);
#pragma unroll
                for (int i=0; i<P; ++i) x.set(i,x.get(i)+r.get(i));
                if (g.out_resid) x.write(g.out_resid+offset+j);
            }
        }
#pragma unroll
        for (int i=0; i<P; ++i)
            a.slot(k*P+i) = j<g.d ? x.get(i) : (Soft ? -__builtin_inff() : 0.f);
    }
    float scale;
    if constexpr (Soft) {
        float peak=combine<Threads,base_ops::max>(a,partial);
        sub(a,a,peak);
        kittens::exp(a,a);
        scale=1.f/combine<Threads,base_ops::sum>(a,partial);
    } else {
        if (g.bias) {
            float mean=combine<Threads,base_ops::sum>(a,partial)/g.d;
#pragma unroll
            for (int i=0; i<I; ++i) {
                int j=(i/P*Threads+threadIdx.x%Threads)*P;
                if (j<g.d) a.slot(i)-=mean;
            }
        }
        rv_fl<64*I> square;
        mul(square,a,a);
        scale=rsqrtf(combine<Threads,base_ops::sum>(square,partial)/g.d+g.eps);
    }
#pragma unroll
    for (int k=0; k<I/P; ++k) {
        int j=(k*Threads+threadIdx.x%Threads)*P;
        if (j<g.d) {
            packet<T,P> y,w,b;
            if (!Soft) {
                w.read(g.weight+j);
                if (g.bias) b.read(g.bias+j);
            }
#pragma unroll
            for (int i=0; i<P; ++i) {
                float t=a.slot(k*P+i)*scale;
                if (!Soft) {
                    t*=w.get(i);
                    if (g.bias) t+=b.get(i);
                }
                y.set(i,t);
            }
            y.write(g.out+offset+j);
        }
    }
    return;
}

template<bool Soft, int Threads, int I, int P, class T>
inline void submit(row_args<T> g, int waves, hipStream_t stream) {
    unsigned per_block = 64*waves/Threads;
    unsigned blocks = (unsigned(g.rows)+per_block-1)/per_block;
    rows_kernel<T,Soft,Threads,I,P><<<blocks,64*waves,0,stream>>>(g);
    return;
}
} // namespace hk_ops::detail
