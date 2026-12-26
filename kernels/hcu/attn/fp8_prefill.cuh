// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "fp8_core.cuh"

namespace hk_ops::attention::ocp {
__device__ inline unsigned four(F4 x) {
    unsigned t=__builtin_hcu_cvt_pk_fp8_f32(x[0],x[1],0,false);
    return __builtin_hcu_cvt_pk_fp8_f32(x[2],x[3],t,true);
}
__device__ inline I2 half4(I4 t,int j) { return I2{t[j*2],t[j*2+1]}; }
__device__ inline float other(float x,int lane) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(lane*4,__float_as_int(x)));
}
template<bool Mixed>
__device__ inline F4 mma(I2 a,I2 b,F4 z,int fa,int fb) {
    if constexpr (Mixed) {
        if (fa) return fb ? kittens::arch::mmac_fp8<E,E>(a,b,z) : kittens::arch::mmac_fp8<E,A>(a,b,z);
        if (fb) return kittens::arch::mmac_fp8<A,E>(a,b,z);
    }
    return kittens::arch::mmac_fp8<A,A>(a,b,z);
}

__device__ inline void dma(unsigned dst,const byte* x,unsigned bytes,unsigned off) {
    uintptr_t a=(uintptr_t)x;
    I4 s={int(a),int(a>>32),int(bytes),0x20000};
#pragma unroll
    for (int j=0;j<3;j++) s[j]=__builtin_amdgcn_readfirstlane(s[j]);
    unsigned saved;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winline-asm"
    asm volatile("s_mov_b32 %0,m0\n s_mov_b32 m0,%1\n s_nop 0\n"
                 "buffer_load_dwordx4 %2,%3,0 offen lds\n s_mov_b32 m0,%0"
                 :"=&s"(saved):"s"(dst),"v"(off),"s"(s):"m0","memory");
#pragma clang diagnostic pop
    return;
}

// Each panel is 1024 bytes. Consume the oldest two while the other two
// complete. The second wait is also a data dependency on both remaining reads.
template<bool Transpose>
__device__ inline void panels(unsigned a, I4 (&x)[4]) {
#pragma unroll
    for (int j=0;j<4;j++) {
        if constexpr (Transpose)
            asm volatile("ds_read_m32x32_b8 %0,%1":"=v"(x[j]):"v"(a+1024*j):"memory");
        else
            asm volatile("ds_read_b128 %0,%1":"=v"(x[j]):"v"(a+1024*j):"memory");
    }
    asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(x[0]),"+v"(x[1]) :: "memory");
    return;
}
__device__ inline void ready() {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    return;
}

template<int D, int Fold, bool Paged, bool Mixed>
__global__ __launch_bounds__(256) void prefill(Params p, int tiles) {
    constexpr int Span=64/Fold, N=D/16;
    __shared__ __align__(1024) I4 sm_k[4*D], sm_v[4*D];
    int b=blockIdx.x/tiles, start=(blockIdx.x-b*tiles)*Span;
    int w=threadIdx.x/64, lane=threadIdx.x%64, u=lane%16, q=lane/16;
    Sequence seq;
    if (!seq.load(p,b) || start>=seq.nq) return;
    int first=start+w/Fold*16, r=first+u;
    int h=blockIdx.y*Fold+w%Fold, hk=h/(p.h/p.hk);
    int begin=max(0,start+seq.lo)/64*64, end=min(seq.nk,min(seq.nq,start+Span)+seq.hi);
    if (p.splits>1) {
        int blocks=(max(0,end-begin)+63)/64;
        end=min(end,begin+int(blocks*(blockIdx.z+1)/p.splits)*64);
        begin+=blocks*blockIdx.z/p.splits*64;
    }
    float factor=p.scale*p.sq[h*p.iq]*p.sk[hk*p.ik]*1.4426950408889634f;
    float vs=p.sv[hk*p.iv]*0x1p-8f;
    I4 query[D/64]={};
    F4 acc[N]={};
    float top=-INFINITY, den=0;
    if (r<seq.nq) {
#pragma unroll
        for (int i=0;i<D/64;i++)
            __builtin_memcpy(&query[i],p.q+(size_t(seq.qs+r)*p.h+h)*D+64*i+16*q,16);
    }
    auto stage=[&]<bool V>(int base) {
        constexpr int Width=V ? 32 : 16;
        const byte* src=V ? p.v : p.k;
        auto sm=V ? sm_v : sm_k;
        unsigned stride=D*p.hk;
        // Match the low/high probability words (rows 4q and 16+4q).
        int t=lane/2;
        int row=V ? t%4+4*(t/8)+16*((t/4)%2) : u;
        int col=V ? (lane%2)*16 : q*16;
#pragma unroll
        for (int step=0;step<D/64;step++) {
            int j=step*4+w;
            int r0=base+j%(64/Width)*Width;
            int dx=j/(64/Width)*(V ? 32 : 64);
            unsigned dst=__builtin_amdgcn_readfirstlane(unsigned((uintptr_t)sm)+1024*j);
            size_t at=seq.ks+r0;
            bool good=r0<seq.nk;
            if constexpr (Paged) {
                auto load=[&](int key) {
                    int id=-1;
                    if (key<seq.nk) id=p.table[size_t(b)*p.pitch+page_of(p,key)];
                    return int(__builtin_amdgcn_readfirstlane(id));
                };
                int id=load(r0);
                // A 32-row V panel may straddle two 16-row pages.
                if (V && (p.page&31)) {
                    int second=load(r0+16);
                    int key=r0+row;
                    int phys=row<16 ? id : second;
                    I4 x{};
                    if (key<seq.nk && unsigned(phys)<unsigned(p.pages)) {
                        size_t pos=size_t(phys)*p.page+(key-page_of(p,key)*p.page);
                        __builtin_memcpy(&x,src+(pos*p.hk+hk)*D+dx+col,16);
                    }
                    sm[j*64+lane]=x;
                    continue;
                }
                good=good && unsigned(id)<unsigned(p.pages);
                at=size_t(unsigned(id))*p.page+(r0-page_of(p,r0)*p.page);
            }
            unsigned bytes=good ? (min(Width,seq.nk-r0)-1)*stride+D : 0;
            dma(dst,src+((good ? at : 0)*p.hk+hk)*D,bytes,row*stride+dx+col);
        }
        return;
    };
    if (begin<end) stage.template operator()<false>(begin);
#pragma unroll 1
    for (int base=begin;base<end;base+=64) {
        ready();
        stage.template operator()<true>(base);
        F4 z[4]={};
#pragma unroll
        for (int i=0;i<D/64;i++) {
            I4 k[4];
            panels<false>(unsigned((uintptr_t)sm_k)+4096*i+16*lane,k);
#pragma unroll
            for (int j=0;j<4;j++) {
                if (j==2) asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(k[2]),"+v"(k[3]) :: "memory");
#pragma unroll
                for (int s=0;s<2;s++)
                    z[j]=mma<Mixed>(half4(k[j],s),half4(query[i],s),z[j],p.fk,p.fq);
            }
        }
        float mx=top;
#pragma unroll
        for (int j=0;j<4;j++)
#pragma unroll
            for (int s=0;s<4;s++) {
                int pos=base+j*16+q*4+s;
                float value=pos>=r+seq.lo && pos<=r+seq.hi && pos<seq.nk ? z[j][s]*factor : -INFINITY;
                z[j][s]=value;
                mx=fmaxf(mx,value);
            }
        mx=fmaxf(mx,other(mx,lane^32));
        mx=fmaxf(mx,other(mx,lane^16));
        float safe=mx==-INFINITY ? 0.f : mx, alpha=__builtin_amdgcn_exp2f(top-safe);
        den*=alpha;
        top=mx;
#pragma unroll
        for (int i=0;i<N;i++) acc[i]*=alpha;
        I2 prob[2];
#pragma unroll
        for (int j=0;j<4;j++) {
#pragma unroll
            for (int s=0;s<4;s++) {
                float v=__builtin_amdgcn_exp2f(z[j][s]-safe);
                den+=v;
                z[j][s]=v*0x1p8f;
            }
            if (j%2) prob[j/2]=I2{int(four(z[j-1])),int(four(z[j]))};
        }
        ready();
        if (base+64<end) stage.template operator()<false>(base+64);
#pragma unroll
        for (int i=0;i<D/64;i++) {
            I4 v[4];
            panels<true>(unsigned((uintptr_t)sm_v)+4096*i+16*lane,v);
#pragma unroll
            for (int j=0;j<4;j++) {
                if (j==2) asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(v[2]),"+v"(v[3]) :: "memory");
#pragma unroll
                for (int s=0;s<2;s++) {
                    auto& f=acc[4*i+2*(j/2)+s];
                    f=mma<Mixed>(half4(v[j],s),prob[j%2],f,p.fv,0);
                }
            }
        }
    }
    den+=other(den,lane^32);
    den+=other(den,lane^16);
    if (r<seq.nq) {
        float f=den ? vs/den : 0.f, l=den ? top*0.6931471805599453f+logf(den) : -INFINITY;
#pragma unroll
        for (int i=0;i<N;i++)
#pragma unroll
            for (int s=0;s<4;s++) finish<D>(p,seq.qs+r,h,16*i+4*q+s,acc[i][s]*f,l);
    }
    return;
}
} // namespace hk_ops::attention::ocp
