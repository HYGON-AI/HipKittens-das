// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "../bf16fp32/kernel.cuh"
#include "../fp16fp32/kernel.cuh"
#include "../../ops/tensor.cuh"
#include <optional>

namespace hk_gemm::epilogue {
using hk_ops::tensor;
template<class T> concept scalar = std::is_same_v<T,bf16> || std::is_same_v<T,half>;

enum class op {
    noop, silu, scale, bias, residual_add, rmsnorm, rmsnorm_scale,
    swiglu, rmsnorm_swiglu, rope, rmsnorm_rope, qkv, inv_rms, residual_rms, residual_rms_gamma
};

namespace impl {
namespace gd = hk_gemm::detail;
template<op O> constexpr bool gated = O==op::swiglu || O==op::rmsnorm_swiglu;
template<op O> constexpr bool rotated = O==op::rope || O==op::rmsnorm_rope || O==op::qkv;
template<op O> constexpr bool paired = gated<O> || rotated<O>;
template<op O> constexpr bool producer = O>=op::inv_rms;
template<op O> constexpr bool normalized = O==op::rmsnorm || O==op::rmsnorm_scale ||
    O==op::rmsnorm_swiglu || O==op::rmsnorm_rope || O==op::qkv;

// Each specialization carries just its own auxiliary operands.
template<op O,class T> struct extra {};
template<class T> struct extra<op::scale,T> { float* alpha; float value; };
template<class T> struct extra<op::bias,T> { T* bias; };
template<class T> struct extra<op::residual_add,T> { T* residual; };
template<class T> struct extra<op::rmsnorm,T> { float* r; };
template<class T> struct extra<op::rmsnorm_scale,T> : extra<op::rmsnorm,T> { T* gamma; };
template<class T> struct extra<op::rmsnorm_swiglu,T> : extra<op::rmsnorm,T> {};
template<class T> struct extra<op::rope,T> { T *cs,*sn; int half_d; };
template<class T> struct extra<op::rmsnorm_rope,T> : extra<op::rope,T> { float* r; };
template<class T> struct extra<op::qkv,T> : extra<op::rmsnorm_rope,T> { T *wk,*wv,*yk,*yv; int v; };
template<class T> struct extra<op::inv_rms,T> { float* part; };
template<class T> struct extra<op::residual_rms,T> : extra<op::inv_rms,T> { T* residual; };
template<class T> struct extra<op::residual_rms_gamma,T> : extra<op::residual_rms,T> { T *gamma,*hg; };

template<op O,class T> struct params : extra<O,T> {
    T *x,*w,*y;
    int m,n,k;
};

template<class T> __device__ inline float wide(T x) {
    return base_types::convertor<float,T>::convert(x);
}
template<class T> __device__ inline T narrow(float x) {
    asm volatile("" : "+v"(x));
    return base_types::convertor<T,float>::convert(x);
}
__device__ inline float activate(float x) {
    constexpr float log2e=1.4426950408889634f;
    // Do not overflow exp(-x), or round a small but representable product to zero.
    float y=x < -80.f ? (x*0x1p-64f)*__builtin_amdgcn_exp2f(x*log2e+64.f)
                      : x*__builtin_amdgcn_rcpf(1.f+__builtin_amdgcn_exp2f(-x*log2e));
    asm volatile("" : "+v"(y));
    return __builtin_copysignf(y,x);
}
__device__ inline float sum16(float x) {
    x+=arch::permute_row<0x128>(x);
    x+=arch::permute_row<0x124>(x);
    x+=arch::permute_row<0x4e>(x);
    return x+arch::permute_row<0xb1>(x);
}

#ifdef KITTENS_GFX936
template<class T> __device__ inline uint32_t encode(float a,float b) {
    if constexpr (std::is_same_v<T,bf16>) {
        auto bits=[](float x) {
            uint32_t u=std::bit_cast<uint32_t>(x);
            return (u+0x7fffu+((u>>16)&1u))>>16;
        };
        return bits(a)|(bits(b)<<16);
    }
    return arch::fp16_pair_bits(a,b);
}

// For a fixed slot s, lane 16*q+r owns (r,4*s+q). XOR the half-vector
// into the quadrant so both read and write phases use distinct banks.
template<int R,int W,class T,class L,class Space>
__device__ inline void native_store(mat<T> out,const rt_fl<R,W,L>& z,int row,int col,Space& buf) {
    __syncthreads();
    auto* mem=reinterpret_cast<uint32_t*>(&buf)+warpid()*512;
    int r=laneid()%16,q=laneid()/16;
#pragma unroll
    for (int i=0;i<R/16;i++) {
#pragma unroll
        for (int j=0;j<W/16;j++)
#pragma unroll
            for (int l=0;l<2;l++) {
                const auto& x=z.tiles[i][j];
                mem[128*j+64*l+16*(q^l)+r]=encode<T>(x.slot(2*l),x.slot(2*l+1));
            }
        arch::wait_lds();
#pragma unroll
        for (int t=0;t<W/32;t++) {
            int j=2*t+q/2,l=q%2;
            uint32_t a[4],v[4];
#pragma unroll
            for (int k=0;k<4;k++) a[k]=mem[128*j+64*l+16*(k^l)+r];
#pragma unroll
            for (int k=0;k<2;k++) {
                v[k]=(a[2*k]&65535u)|(a[2*k+1]<<16);
                v[k+2]=(a[2*k]>>16)|(a[2*k+1]&0xffff0000u);
            }
            __builtin_memcpy(__builtin_assume_aligned(&out[{row+16*i+r,col+16*j+8*l}],16),v,16);
        }
        if (i+1<R/16) arch::wait_lds();
    }
    return;
}
#endif

template<op O,class T> __device__ inline float apply(const params<O,T>& p,float x,int r,int c) {
    if constexpr (O==op::silu) return activate(x);
    if constexpr (O==op::scale) return x*(p.alpha?*p.alpha:p.value);
    if constexpr (O==op::bias) return x+wide(p.bias[c]);
    if constexpr (O==op::residual_add || O>=op::residual_rms)
        return x+wide(p.residual[size_t(r)*p.n+c]);
    if constexpr (O==op::rmsnorm) return x*p.r[r];
    if constexpr (O==op::rmsnorm_scale) return x*p.r[r]*wide(p.gamma[c]);
    return x;
}

template<op O,class T> __device__ inline void rotate(const params<O,T>& p,int a,int u,
                                                     float x,float y,bool value) {
    int d=p.half_d,j=u%d;
    int c=p.sn ? (u/d)*(2*d)+j : 2*u;
    size_t offset=size_t(a)*p.n+c;
    float co=1.f,si=0.f;
    if (!value) {
        size_t k=size_t(a)*d+j;
        co=wide(p.cs[p.sn?k:2*k]);
        si=p.sn?wide(p.sn[k]):-wide(p.cs[2*k+1]);
    }
    p.y[offset]=narrow<T>(x*co-y*si);
    p.y[offset+(p.sn?d:1)]=narrow<T>(y*co+x*si);
    return;
}

template<bool Mask,op O,class T,int R,int C,class L,class Space>
__device__ inline void emit(params<O,T> p,int row,int col,bool value,rt_fl<R,C,L>& z,Space& buf) {
    constexpr int W=gated<O>?C/2:C;
    float ready[4]{};
    constexpr bool pack=!Mask && !rotated<O> && W>=32;
#ifdef KITTENS_GFX936
    if constexpr (producer<O>) __syncthreads();
#endif
#pragma unroll
    for (int i=0;i<R/16;i++) {
#pragma unroll
        for (int j=0;j<C/16;j+=paired<O>?2:1) {
#ifdef KITTENS_GFX936
            float squares=0;
#endif
#pragma unroll
            for (int s=0;s<4;s++) {
#ifdef KITTENS_GFX936
                int a=row+16*i+laneid()%16,b=4*s+laneid()/16;
#else
                int a=row+16*i+4*(laneid()/16)+s,b=laneid()%16;
#endif
                if constexpr (R==64 && O==op::silu)
                    if (s==0) arch::schedule_boundary();
                int c=col+16*j+b;
                float x=z.tiles[i][j].slot(s);
                if constexpr (paired<O>) {
                    int u=(col+16*j)/2+b;
                    if (Mask && (a>=p.m || u>=p.n/2)) continue;
                    float y=z.tiles[i][j+1].slot(s);
                    if constexpr (normalized<O>) { x*=p.r[a]; y*=p.r[a]; }
                    if constexpr (gated<O>) {
                        x=activate(x)*y;
                        if constexpr (pack) z.tiles[i][j/2].slot(s)=x;
                        else p.y[size_t(a)*(p.n/2)+u]=narrow<T>(x);
                    } else rotate(p,a,u,x,y,value);
                } else {
                    bool ok=!Mask || (a<p.m && c<p.n);
                    // Keep at most four independent exponential chains live on the largest tile.
                    if constexpr (R==64 && O==op::silu)
                        asm volatile("" : "+v"(x) : "v"(ready[s]));
                    x=ok?apply(p,x,a,c):0.f;
                    if constexpr (R==64 && O==op::silu) ready[s]=x;
                    if constexpr (pack) z.tiles[i][j].slot(s)=x;
                    else if (ok) p.y[size_t(a)*p.n+c]=narrow<T>(x);
                    if constexpr (O==op::residual_rms_gamma)
                        if (ok) p.hg[size_t(a)*p.n+c]=narrow<T>(x*wide(p.gamma[c]));
                    if constexpr (producer<O>) {
#ifdef KITTENS_GFX936
                        squares+=x*x;
#else
                        float sq=sum16(x*x);
                        if (ok && !b) p.part[size_t(c/16)*p.m+a]=sq;
#endif
                    }
                }
            }
#ifdef KITTENS_GFX936
            if constexpr (producer<O>) {
                auto* f=reinterpret_cast<float*>(&buf)+64*warpid();
                int u=laneid()%16,a=row+16*i+u;
                f[laneid()]=squares;
                arch::wait_lds();
                if (laneid()<16 && a<p.m && col+16*j<p.n)
                    p.part[size_t(col/16+j)*p.m+a]=(f[u]+f[u+16])+(f[u+32]+f[u+48]);
                arch::wait_lds();
            }
#endif
        }
    }
    if constexpr (pack) {
        mat<T> dst{p.y,1,1,p.m,gated<O>?p.n/2:p.n};
        auto write=[&](const auto& result) {
#ifdef KITTENS_GFX936
            native_store(dst,result,row,gated<O>?col/2:col,buf);
#else
            gd::lds_pk(dst,result,{row/R,col/C},buf);
#endif
        };
        if constexpr (gated<O>) {
            rt_fl<R,W,L> result;
#pragma unroll
            for (int i=0;i<R/16;i++)
#pragma unroll
                for (int j=0;j<W/16;j++) result.tiles[i][j]=z.tiles[i][j];
            write(result);
        } else write(z);
    }
    return;
}
} // namespace impl
} // namespace hk_gemm::epilogue
