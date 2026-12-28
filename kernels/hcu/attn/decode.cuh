// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "paged.cuh"

namespace hk_ops::attention::detail {
namespace decode {
template<int Mask>
__device__ inline float permute(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x),Mask,15,15,false));
}

// Broadcast a subgroup dot product without crossing a token boundary.
template<int L>
__device__ inline float dot_sum(float z) {
    z+=permute<0xb1>(z);
    z+=permute<0x4e>(z);
    if constexpr (L>=8) z+=permute<0x141>(z);
    if constexpr (L>=16) z+=permute<0x140>(z);
    if constexpr (L==32) z+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z),0x401f));
    return z;
}

// L consecutive lanes cover D features. Each of the R subgroups maintains
// independent online softmax states for up to F heads sharing the same KV.
template<class T, int D, int F, int U>
__global__ __launch_bounds__(256) void streaming(Paged<T> p, int per) {
    constexpr int W=256, L=D/8, R=W/L;
    using Pack=hk_ops::detail::packet<T,8>;
    const int sub=threadIdx.x/L, lane=threadIdx.x%L;
    const int rows=p.nq, g=p.h/p.hk;
    int b, head, tile;
    if (!slice<D>(p,rows,p.hk*per*rows,b,head,tile)) return;
    const int r=head%rows, hk=head/rows/per, h0=hk*g+(head/rows%per)*F;
    const int count=min(F,(hk+1)*g-h0);
    int first=min(p.nk,max(0,p.diag_lo+r));
    int end=min(p.nk,p.diag_hi+r+1);
    int chunks=(max(0,end-first)+R-1)/R, s=blockIdx.y;
    end=min(end,first+int(int64_t(chunks)*(s+1)/p.splits)*R);
    first+=int(int64_t(chunks)*s/p.splits)*R;

    float q[F][8], o[F][8]={}, top[F], den[F]={};
#pragma unroll
    for (int j=0; j<F; ++j) {
        Pack a;
        auto src=p.q+(size_t(r)*p.h+h0+min(j,count-1))*D+8*lane;
        if constexpr (U==1) __builtin_memcpy(a.v,src,16);
        else a.read(src);
#pragma unroll
        for (int i=0; i<8; ++i) q[j][i]=a.get(i);
        top[j]=-INFINITY;
    }

    if constexpr (U==1) {
        // Natural alignment only. A masked element must never contribute a
        // poisoned V, even if its weight rounds to zero.
        auto fetch=[&](int t, Pack& k, Pack& v) {
            k={}; v={};
            if (t<end) {
                int ix=t/p.page, id=p.table[ix];
                if (unsigned(id)<unsigned(p.pages)) {
                    size_t pos=((size_t(id)*p.page+(t-ix*p.page))*p.hk+hk)*D+lane*8;
                    __builtin_memcpy(k.v,p.k+pos,16);
                    __builtin_memcpy(v.v,p.v+pos,16);
                }
            }
            return;
        };
        Pack k,v;
        fetch(first+sub,k,v);
#pragma unroll 1
        for (int t=first; t<end; t+=R) {
            Pack nk,nv;
            fetch(t+sub+R,nk,nv);
            float dot[F]={};
#pragma unroll
            for (int i=0; i<8; ++i) {
                float x=k.get(i);
#pragma unroll
                for (int j=0; j<F; ++j) dot[j]=fmaf(q[j][i],x,dot[j]);
            }
#pragma unroll
            for (int j=0; j<F; ++j) {
                float z=t+sub<end ? dot_sum<L>(dot[j])*p.scale*1.4426950408889634f : -INFINITY;
                float m=fmaxf(top[j],z), safe=m==-INFINITY ? 0.f : m;
                float a=__builtin_amdgcn_exp2f(top[j]-safe), w=__builtin_amdgcn_exp2f(z-safe);
                den[j]=den[j]*a+w;
                top[j]=m;
#pragma unroll
                for (int i=0; i<8; ++i) o[j][i]=o[j][i]*a+w*v.get(i);
            }
            k=nk;
            v=nv;
        }
    } else {
        const int shift=__ffs(p.page)-1;
        const bool power=(p.page&(p.page-1))==0;
#pragma unroll 1
        for (int t=first; t<end; t+=R*U) {
            // Clamp before the page-table load, then mask both K and V.
            // Invalid physical pages model zero keys and values.
            int ids[U], off[U];
#pragma unroll
            for (int j=0; j<U; ++j) {
                int key=min(t+sub+j*R,end-1);
                int ix=power ? key>>shift : key/p.page;
                ids[j]=p.table[ix];
                off[j]=key-ix*p.page;
            }
            Pack k[U],v[U];
            bool ok[U];
#pragma unroll
            for (int j=0; j<U; ++j) {
                ok[j]=t+sub+j*R<end && unsigned(ids[j])<unsigned(p.pages);
                int id=unsigned(ids[j])<unsigned(p.pages) ? ids[j] : 0;
                size_t pos=((size_t(id)*p.page+off[j])*p.hk+hk)*D+lane*8;
                k[j].read(p.k+pos);
                v[j].read(p.v+pos);
            }
            float dots[F][U];
#pragma unroll
            for (int j=0; j<U; ++j) {
                float dot[F]={};
#pragma unroll
                for (int i=0; i<8; ++i) {
                    float x=ok[j] ? k[j].get(i) : 0.f;
#pragma unroll
                    for (int h=0; h<F; ++h) dot[h]=fmaf(q[h][i],x,dot[h]);
                }
#pragma unroll
                for (int h=0; h<F; ++h) {
                    float z=dot_sum<L>(dot[h])*p.scale*1.4426950408889634f;
                    dots[h][j]=t+sub+j*R<end ? z : -INFINITY;
                }
            }
#pragma unroll
            for (int h=0; h<F; ++h) {
                float m=top[h];
#pragma unroll
                for (int j=0; j<U; ++j) m=fmaxf(m,dots[h][j]);
                float safe=m==-INFINITY ? 0.f : m;
                float a=__builtin_amdgcn_exp2f(top[h]-safe);
                den[h]*=a;
                top[h]=m;
#pragma unroll
                for (int i=0; i<8; ++i) o[h][i]*=a;
#pragma unroll
                for (int j=0; j<U; ++j) {
                    float w=__builtin_amdgcn_exp2f(dots[h][j]-safe);
                    den[h]+=w;
#pragma unroll
                    for (int i=0; i<8; ++i) o[h][i]+=w*(ok[j] ? v[j].get(i) : 0.f);
                }
            }
        }
    }

    // A single rendezvous. Merge partial states in ascending subgroup order.
    __shared__ float tail[F][10][W+L];
#pragma unroll
    for (int j=0; j<F; ++j) {
        tail[j][8][threadIdx.x]=top[j];
        tail[j][9][threadIdx.x]=den[j];
#pragma unroll
        for (int i=0; i<8; ++i) tail[j][i][threadIdx.x]=o[j][i];
    }
    __syncthreads();
    for (int t=threadIdx.x; t<count*D; t+=W) {
        int j=t/D, i=t%D/L, h=h0+j;
        float m=-INFINITY, d=0, x=0;
#pragma unroll 1
        for (int u=lane; u<W; u+=L) {
            float z=tail[j][8][u], n=fmaxf(m,z), safe=n==-INFINITY ? 0.f : n;
            float a=__builtin_amdgcn_exp2f(m-safe), w=__builtin_amdgcn_exp2f(z-safe);
            d=d*a+tail[j][9][u]*w;
            x=x*a+tail[j][i][u]*w;
            m=n;
        }
        float y=d ? x/d : 0.f;
        size_t dst=(size_t(r)*p.h+h)*D+lane*8+i;
        if (p.part) p.part[dst]=y;
        else p.o[dst]=base_types::convertor<T,float>::convert(y);
        if (p.lse && t%D==0) p.lse[size_t(h)*p.ld+r]=d ? m*0.6931471805599453f+logf(d) : -INFINITY;
    }
    return;
}
} // namespace decode

template<int D, class T>
inline bool use_decode(Paged<T> p, int extent, hipStream_t stream, int device) {
    if (p.nq>4 || (p.cq && p.nq!=1)) return false;
    bool aligned=aligned_io(p);
    int g=p.h/p.hk, cu=hk_ops::detail::checked_cu(device);
    if (long_eligible<D>(p,aligned) &&
        (p.nq>1 || (g%4==0 && (!p.cq || int64_t(p.batch)*(p.h/4)>=2*cu)))) return false;

    int per=1+(g-1)/2;
    int64_t blocks=int64_t(p.batch)*p.hk*per*p.nq;
    hk_ops::detail::require(blocks<=INT_MAX,"decode grid too large");
    // Packed requests can contain empty query segments. Keep those and
    // captured streams single-node, with no workspace or host prefix reads.
    if (!p.cq && extent>=1024) {
        int limit=std::min({32,extent/512,int((2*cu+blocks-1)/blocks)});
        p.splits=bounded_splits<D>(p,limit,stream);
    }
    auto issue=[&]() {
        dim3 grid(int(blocks),p.splits);
        if (!aligned) decode::streaming<T,D,2,1><<<grid,256,0,stream>>>(p,per);
        else if (g==1) decode::streaming<T,D,1,8><<<grid,256,0,stream>>>(p,per);
        else decode::streaming<T,D,2,8><<<grid,256,0,stream>>>(p,per);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (p.splits==1) issue();
    else split_launch<D>(p,issue,stream);
    return true;
}
} // namespace hk_ops::attention::detail
