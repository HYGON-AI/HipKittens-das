// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_mla::detail {
using byte=unsigned char;
using F4=arch::f32x4;

__device__ inline float unit(const float* x) {
    return x ? __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(*x))) : 1.f;
}

__device__ inline float exp2_fast(float x) {
    // The native exponential flushes subnormal results to zero.
    return x<-126.f ? __builtin_amdgcn_exp2f(x+64.f)*0x1p-64f : __builtin_amdgcn_exp2f(x);
}

// Equal positive infinities carry the same weight. Empty partials are
// discarded by the caller before selecting the running maximum.
__device__ inline float weight(float x,float peak) {
    float d=x==peak ? 0.f : x-peak;
    return exp2_fast(d*1.4426950408889634f);
}

// One side is the peak. Only the smaller score needs an exponential.
__device__ inline void weights(float top,float z,float m,float& a,float& w) {
    float lo=__builtin_fminf(top,z);
    float diff=lo==m ? 0.f : lo-m;
    float e=exp2_fast(diff*1.4426950408889634f);
    a=top==m ? 1.f : e;
    w=z==m ? 1.f : e;
    return;
}

__device__ inline F4 unpack(unsigned word,int format) {
#ifdef KITTENS_GFX938
    auto a=format==3 ? __builtin_amdgcn_cvt_pk_f32_bf8(word,false)
                     : __builtin_amdgcn_cvt_pk_f32_fp8(word,false);
    auto b=format==3 ? __builtin_amdgcn_cvt_pk_f32_bf8(word,true)
                     : __builtin_amdgcn_cvt_pk_f32_fp8(word,true);
    return {a[0],a[1],b[0],b[1]};
#else
    (void)word; (void)format;
    return {};
#endif
}

__device__ inline F4 read4(const void* ptr,size_t i,int fmt) {
    if (fmt>=2) {
        unsigned x;
        __builtin_memcpy(&x,static_cast<const byte*>(ptr)+i,4);
        return unpack(x,fmt);
    }
    unsigned short x[4];
    __builtin_memcpy(x,static_cast<const byte*>(ptr)+2*i,8);
    F4 y;
#pragma unroll
    for (int j=0;j<4;++j)
        y[j]=fmt ? __half2float(__ushort_as_half(x[j])) : __uint_as_float(unsigned(x[j])<<16);
    return y;
}

__device__ inline size_t lse_index(const args& p,int row) {
    if (p.token_major) return row;
    int t=row/p.h,h=row%p.h;
    return p.packed ? size_t(h)*p.tq+t : (size_t(t/p.nq)*p.h+h)*p.nq+t%p.nq;
}

__device__ inline void store(const args& p,int row,int d,float y) {
    size_t i=size_t(row)*512+d;
#ifdef KITTENS_GFX938
    if (p.fo==2)
        static_cast<fp8e4m3*>(p.o)[i]=arch::encode_fp8<fp8e4m3,true>(y/(p.so ? p.so[(row%p.h)*p.io] : 1.f));
    else
#endif
    {
        unsigned short bits=p.fo ? __half_as_ushort(__float2half_rn(y)) : arch::bf16_bits(y);
        __builtin_memcpy(static_cast<byte*>(p.o)+i*2,&bits,2);
    }
    return;
}

__device__ inline void output(const args& p,int row,int d,float y,float z) {
    store(p,row,d,y);
    if (!d && p.lse) p.lse[lse_index(p,row)]=z;
    return;
}

__device__ inline void finish(const args& p,int row,int d,float y,float z) {
    if (p.splits==1) output(p,row,d,y,z);
    else {
        const size_t n=size_t(p.h)*p.active_tq;
        size_t entry=blockIdx.y*n+row;
        p.part[n*p.splits+entry*512+d]=y;
        if (!d) p.part[entry]=z;
    }
    return;
}

// A packed single-step grid has one producer per batch/head even if
// some queries are empty. Use its prefix directly, without a binary search.
template<int V> __global__ __launch_bounds__(512/V) void join_single(args p) {
    // Match the scalar join when the compiler vectorizes the four components.
#pragma clang fp contract(off)
    int b=blockIdx.y;
    int qs=sequence::scalar(p.cq+b),qe=sequence::scalar(p.cq+b+1);
    int end=sequence::scalar(p.cq+p.b);
    if (unsigned(end)>unsigned(p.active_tq) || unsigned(qs)>=unsigned(end) ||
        (!b && qs) || qe!=qs+1) return;
    int row=qs*p.h+blockIdx.x,d=threadIdx.x*V;
    size_t n=size_t(p.h)*p.active_tq;
    using pack=float __attribute__((ext_vector_type(V)));
    pack acc{};
    float top=-INFINITY,den=0.f;
    for (int s=0;s<p.splits;++s) {
        size_t entry=size_t(s)*n+row;
        float z=p.part[entry];
        if (z==-INFINITY) continue;
#ifdef KITTENS_GFX938
        // A NaN sink on one partial must survive maxNum in the merge.
        if (__builtin_isnan(z)) den=z;
#endif
        float m=__builtin_fmaxf(z,top);
        float a,w;
        weights(top,z,m,a,w);
        pack v;
        __builtin_memcpy(&v,p.part+n*p.splits+entry*512+d,sizeof(v));
#pragma unroll
        for (int i=0;i<V;++i) acc[i]=acc[i]*a+w*v[i];
        den=den*a+w;
        top=m;
    }
#pragma unroll
    for (int i=0;i<V;++i) store(p,row,d+i,den ? acc[i]/den : 0.f);
    if (!d && p.lse) p.lse[lse_index(p,row)]=den ? top+logf(den) : -INFINITY;
    return;
}

// Normalized FP32 partials. The merge order is independent of scheduling.
template<int D>
__global__ __launch_bounds__(D) void join_parts(args p) {
#pragma clang fp contract(off)
    int row=blockIdx.x, d=threadIdx.x;
    if (p.cq) {
        int end_q=__builtin_amdgcn_readfirstlane(p.cq[p.b]);
        if (unsigned(end_q)>unsigned(p.active_tq) || row>=end_q*p.h) return;
        // Search the same prefix as the compact grid. For query t in
        // [qs,qe), the producing tile is floor(qs*H/M)+b+floor((row-qs*H)/M).
        // An earlier midpoint with x<=t lies before or on that tile even
        // with the two floors. A later midpoint with x>t lies after it.
        int t=row/p.h,b=0,hi=p.b;
        bool valid=true;
        while (hi-b>1) {
            int mid=b+(hi-b)/2;
            int x=__builtin_amdgcn_readfirstlane(p.cq[mid]);
            if (unsigned(x)>unsigned(end_q)) { valid=false; break; }
            if (x<=t) b=mid;
            else hi=mid;
        }
        int qs=__builtin_amdgcn_readfirstlane(p.cq[b]);
        int qe=__builtin_amdgcn_readfirstlane(p.cq[b+1]);
        if (!valid || qs<0 || qs>t || qe<=t || qe>end_q || qe-qs>p.nq || (!b && qs)) {
            output(p,row,d,0.f,-INFINITY);
            return;
        }
    }
    size_t n=size_t(p.h)*p.active_tq;
    float sum=0.f,den=0.f,top=-INFINITY;
    for (int s=0;s<p.splits;++s) {
        size_t entry=size_t(s)*n+row;
        float z=p.part[entry];
        if (z==-INFINITY) continue;
#ifdef KITTENS_GFX938
        // A NaN sink on one partial must survive maxNum in the merge.
        if (__builtin_isnan(z)) den=z;
#endif
        float m=__builtin_fmaxf(z,top);
        float a,w;
        weights(top,z,m,a,w);
        sum=sum*a+w*p.part[n*p.splits+entry*D+d];
        den=den*a+w;
        top=m;
    }
    output(p,row,d,den ? sum/den : 0.f,den ? top+logf(den) : -INFINITY);
    return;
}

__device__ inline float dot_sum(float x) {
    x=kittens::detail::reduce16<base_ops::sum>(x);
    x+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),0x401f));
    x+=arch::from_lane(x,laneid()^32);
    return x;
}

// Each lane owns two 4-element latent packs and one positional component.
// The four DPP rows reduce locally before the final two exchanges.
template<int M>
__global__ __launch_bounds__(64) void stream_forward(args p) {
    sequence seq;
    if (!seq.init<M>(p)) return;
    int l=laneid(),first,end;
    seq.range<1>(p,first,end);
    F4 q[M][2],acc[M][2]{};
    float rope[M],top[M],den[M]{},scale[M];
    int low[M],high[M];
#pragma unroll
    for (int j=0;j<M;++j) {
        int row=seq.base+min(j,seq.count-1);
        size_t x=size_t(row)*576;
        q[j][0]=read4(p.q,x+l*8,p.fq);
        q[j][1]=read4(p.q,x+l*8+4,p.fq);
        rope[j]=read4(p.q,x+512+(l&~3),p.fq)[l%4];
        top[j]=-INFINITY;
        scale[j]=p.scale*unit(p.sk)*(p.sq ? p.sq[(row%p.h)*p.iq] : 1.f);
        low[j]=seq.clip(seq.lo+row/p.h);
        high[j]=seq.clip(seq.hi+row/p.h);
    }
#pragma unroll 1
    for (int t=first;t<end;++t) {
        int64_t id=seq.address(p,t);
        if (id<0) continue;
        size_t off=size_t(id)*576;
        F4 a=read4(p.kv,off+l*8,p.fk),b=read4(p.kv,off+l*8+4,p.fk);
        float pe;
        if (p.fk>=2) {
            unsigned word=static_cast<const byte*>(p.kv)[off+512+l];
            pe=unpack(word,p.fk)[0];
        } else {
            unsigned short bits;
            __builtin_memcpy(&bits,static_cast<const byte*>(p.kv)+2*(off+512+l),2);
            pe=p.fk ? __half2float(__ushort_as_half(bits)) : __uint_as_float(unsigned(bits)<<16);
        }
#pragma unroll
        for (int j=0;j<M;++j) {
            float z=pe*rope[j];
#pragma unroll
            for (int i=0;i<4;++i) z+=q[j][0][i]*a[i]+q[j][1][i]*b[i];
            z=dot_sum(z)*scale[j];
            if (t>=low[j] && t<high[j] && z!=-INFINITY) {
                float m=__builtin_fmaxf(top[j],z);
                float u,w;
                weights(top[j],z,m,u,w);
                den[j]=den[j]*u+w;
                top[j]=m;
                acc[j][0]=acc[j][0]*u+a*w;
                acc[j][1]=acc[j][1]*u+b*w;
            }
        }
    }
#pragma unroll
    for (int j=0;j<M;++j) if (j<seq.count) {
        float mul=den[j] ? unit(p.sv)/den[j] : 0.f;
        float z=den[j] ? top[j]+logf(den[j]) : -INFINITY;
#pragma unroll
        for (int i=0;i<8;++i) finish(p,seq.base+j,l*8+i,acc[j][i/4][i%4]*mul,z);
    }
    return;
}
} // namespace hk_mla::detail
