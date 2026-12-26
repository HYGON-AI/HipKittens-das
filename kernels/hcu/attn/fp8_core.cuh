// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <hip/hip_runtime.h>

namespace hk_ops::attention::ocp {
using I2 = kittens::arch::i32x2;
using I4 = int __attribute__((ext_vector_type(4)));
using F4 = kittens::arch::f32x4;
using byte = unsigned char;
using A = kittens::fp8e4m3;
using E = kittens::fp8e5m2;

struct Params {
    const byte *q, *k, *v;
    void* out;
    float* lse;
    const float *sq, *sk, *sv, *so;
    const int *cq, *ck, *table, *length;
    float* part;
    int batch, h, hk, nq, nk, tq, tk, page, pages, pitch, cols;
    int iq, ik, iv, io, lo, hi, fq, fk, fv, fo, splits;
    float scale;
    unsigned reciprocal;
};

__device__ inline int page_of(const Params& p, unsigned r) {
    unsigned i = __umulhi(r, p.reciprocal);
    return int(i + (r-i*p.page >= unsigned(p.page)));
}

struct Sequence {
    int qs, nq, ks, nk, lo, hi;
    __device__ bool load(const Params& p, int b) {
        auto get = [](const int* a) { return int(__builtin_amdgcn_readfirstlane(*a)); };
        qs = p.cq ? get(p.cq+b) : b*p.nq;
        int qe = p.cq ? get(p.cq+b+1) : qs+p.nq;
        if (qs<0 || qe<=qs || qe>p.tq || qe-qs>p.nq || (!b && qs)) return false;
        nq = qe-qs;
        if (p.page) {
            ks = 0;
            nk = get(p.length+b);
            if (unsigned(nk)>unsigned(p.nk) || (nk && page_of(p,nk-1)>=p.cols)) nk=0;
        } else {
            ks = p.ck ? get(p.ck+b) : b*p.nk;
            int ke = p.ck ? get(p.ck+b+1) : ks+p.nk;
            nk = ks>=0 && ke>=ks && ke<=p.tk && ke-ks<=p.nk && (b || !ks) ? ke-ks : 0;
        }
        int shift = p.cq || p.page ? nk-nq : 0;
        lo = shift+p.lo;
        hi = shift+p.hi;
        return true;
    }
};

__device__ inline size_t log_index(const Params& p, int r, int h) {
    if (p.cq) return size_t(h)*p.tq+r;
    return (size_t(r/p.nq)*p.h+h)*p.nq+r%p.nq;
}

__device__ inline void store(const Params& p, size_t i, int h, float x) {
    if (p.fo==2) {
        static_cast<A*>(p.out)[i]=kittens::arch::encode_fp8<A>(x/p.so[h*p.io]);
    } else {
        unsigned short bits = p.fo ? __half_as_ushort(__float2half_rn(x)) : kittens::arch::bf16_bits(x);
        __builtin_memcpy(static_cast<byte*>(p.out)+2*i,&bits,2);
    }
    return;
}

// Normalize each split in FP32. Only the final merge may narrow the output.
template<int D>
__device__ inline void finish(const Params& p, int r, int h, int col, float x, float l) {
    size_t row = size_t(r)*p.h+h;
    if (p.splits>1) {
        size_t n = size_t(p.tq)*p.h;
        float* part = p.part+blockIdx.z*n*(D+1);
        part[row*D+col]=x;
        if (!col) part[n*D+row]=l;
    } else {
        store(p,row*D+col,h,x);
        if (!col && p.lse) p.lse[log_index(p,r,h)]=l;
    }
    return;
}

template<int D> __global__ __launch_bounds__(D) void join_parts(Params p) {
    size_t row=blockIdx.x, i=threadIdx.x, n=size_t(p.h)*p.tq;
    float top=-INFINITY, den=0, x=0;
    const float* part=p.part;
    for (int s=0; s<p.splits; ++s,part+=n*(D+1)) {
        float z=part[n*D+row];
        if (z==-INFINITY) continue;
        float m=fmaxf(z,top), a=expf(top-m), b=expf(z-m);
        x=x*a+part[row*D+i]*b;
        den=den*a+b;
        top=m;
    }
    store(p,row*D+i,row%p.h,den ? x/den : 0.f);
    if (!i && p.lse) p.lse[log_index(p,row/p.h,row%p.h)]=den ? top+logf(den) : -INFINITY;
    return;
}
} // namespace hk_ops::attention::ocp
