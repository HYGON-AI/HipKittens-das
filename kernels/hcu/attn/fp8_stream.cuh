// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kernel.cuh"
#include "fp8_core.cuh"

namespace hk_ops::attention::ocp {
struct alignas(8) Pack {
    uint32_t w[2];

    template<class T>
    __device__ void unpack(float (&v)[8]) const {
#pragma unroll
        for (int i=0;i<2;i++) {
            auto lo=std::is_same_v<T,E> ? __builtin_amdgcn_cvt_pk_f32_bf8(w[i],false)
                                        : __builtin_amdgcn_cvt_pk_f32_fp8(w[i],false);
            auto hi=std::is_same_v<T,E> ? __builtin_amdgcn_cvt_pk_f32_bf8(w[i],true)
                                        : __builtin_amdgcn_cvt_pk_f32_fp8(w[i],true);
            v[i*4]=lo[0];
            v[i*4+1]=lo[1];
            v[i*4+2]=hi[0];
            v[i*4+3]=hi[1];
        }
        return;
    }
};

template<int D,int M,int U,class K,class V>
__global__ __launch_bounds__(256) void streaming(Params p,int per) {
    constexpr int W=256, L=D/8, R=W/L;
    const int sub=threadIdx.x/L, lane=threadIdx.x%L;
    int b=blockIdx.x/per, hk=blockIdx.y;
    Sequence seq;
    if (!seq.load(p,b)) return;
    int group=p.h/p.hk;
    int start=(blockIdx.x-b*per)*M;
    int count=min(M,seq.nq*group-start);
    if (count<=0) return;
    float vs=p.sv[hk*p.iv], ks=p.sk[hk*p.ik]*p.scale*1.4426950408889634f;
    float q[M][8], o[M][8]={}, top[M], den[M]={};
    int low[M], high[M], first=seq.nk, end=0;
#pragma unroll
    for (int j=0; j<M; ++j) {
        int index=start+min(j,count-1), h=hk*group+index/seq.nq, r=index%seq.nq;
        low[j]=max(0,r+seq.lo);
        high[j]=min(seq.nk,r+seq.hi+1);
        first=min(first,low[j]);
        end=max(end,high[j]);
        size_t base=(size_t(seq.qs+r)*p.h+h)*D+lane*8;
        float factor=ks;
        if (p.fq<2) {
            Pack raw;
            __builtin_memcpy(&raw,p.q+base,8);
            if (p.fq) raw.unpack<E>(q[j]);
            else raw.unpack<A>(q[j]);
            factor*=p.sq[h*p.iq];
        } else {
#pragma unroll
            for (int i=0;i<8;i++) {
                unsigned short bits;
                __builtin_memcpy(&bits,p.q+(base+i)*2,2);
                q[j][i]=p.fq==2 ? __uint_as_float(unsigned(bits)<<16) : __half2float(__ushort_as_half(bits));
            }
        }
#pragma unroll
        for (int i=0;i<8;i++) q[j][i]*=factor;
        top[j]=-INFINITY;
    }
    int chunks=(max(0,end-first)+R-1)/R;
    end=min(end,first+int(chunks*(blockIdx.z+1)/p.splits)*R);
    first+=int(chunks*blockIdx.z/p.splits)*R;

    // One load per token for all M slots. Zero invalid physical pages
    // before arithmetic, and apply each query's own diagonal bounds.
#pragma unroll 1
    for (int t=first; t<end; t+=R*U) {
        int ids[U], off[U];
#pragma unroll
        for (int j=0; j<U; ++j) {
            int key=min(t+sub+j*R,end-1);
            int ix=page_of(p,key);
            ids[j]=p.table[size_t(b)*p.pitch+ix];
            off[j]=key-ix*p.page;
        }
        Pack k[U],v[U];
        bool ok[U];
#pragma unroll
        for (int j=0; j<U; ++j) {
            ok[j]=t+sub+j*R<end && unsigned(ids[j])<unsigned(p.pages);
            int id=unsigned(ids[j])<unsigned(p.pages) ? ids[j] : 0;
            size_t pos=((size_t(id)*p.page+off[j])*p.hk+hk)*D+lane*8;
            if constexpr (U==1) {
                __builtin_memcpy(&k[j],p.k+pos,8);
                __builtin_memcpy(&v[j],p.v+pos,8);
            } else {
                __builtin_memcpy(&k[j],__builtin_assume_aligned(p.k+pos,8),8);
                __builtin_memcpy(&v[j],__builtin_assume_aligned(p.v+pos,8),8);
            }
        }
        float dots[M][U];
#pragma unroll
        for (int j=0; j<U; ++j) {
            float dot[M]={}, key[8];
            k[j].template unpack<K>(key);
#pragma unroll
            for (int i=0; i<8; ++i) {
                float x=ok[j] ? key[i] : 0.f;
#pragma unroll
                for (int h=0; h<M; ++h) dot[h]=fmaf(q[h][i],x,dot[h]);
            }
#pragma unroll
            for (int h=0; h<M; ++h) {
                float z=hk_ops::attention::detail::decode::dot_sum<L>(dot[h]);
                int r=t+sub+j*R;
                dots[h][j]=r>=low[h] && r<min(high[h],end) ? z : -INFINITY;
            }
        }
#pragma unroll
        for (int h=0; h<M; ++h) {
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
                float val[8];
                v[j].template unpack<V>(val);
#pragma unroll
                for (int i=0; i<8; ++i) o[h][i]+=w*(ok[j] ? val[i] : 0.f);
            }
        }
    }

    constexpr int Batch=M<2 ? M : 2;
    __shared__ float tail[Batch][10][W+L];
#pragma unroll
    for (int base=0;base<M;base+=Batch) {
        if (base) __syncthreads();
#pragma unroll
        for (int j=0; j<Batch; ++j) {
            tail[j][8][threadIdx.x]=top[j+base];
            tail[j][9][threadIdx.x]=den[j+base];
#pragma unroll
            for (int i=0; i<8; ++i) tail[j][i][threadIdx.x]=o[j+base][i];
        }
        __syncthreads();
        for (int t=threadIdx.x; t<min(Batch,count-base)*D; t+=W) {
            int j=t/D, i=t%D/L, index=start+base+j;
            float m=-INFINITY, d=0, x=0;
#pragma unroll 1
            for (int u=lane; u<W; u+=L) {
                float z=tail[j][8][u], n=fmaxf(m,z), safe=n==-INFINITY ? 0.f : n;
                float a=__builtin_amdgcn_exp2f(m-safe), w=__builtin_amdgcn_exp2f(z-safe);
                d=d*a+tail[j][9][u]*w;
                x=x*a+tail[j][i][u]*w;
                m=n;
            }
            finish<D>(p,seq.qs+index%seq.nq,hk*group+index/seq.nq,lane*8+i,
                      d ? x*(vs/d) : 0.f,d ? m*0.6931471805599453f+logf(d) : -INFINITY);
        }
    }
    return;
}
} // namespace hk_ops::attention::ocp
