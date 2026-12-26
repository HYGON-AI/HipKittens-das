// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "apply.cuh"

namespace hk_gemm::epilogue::impl {
template<int B,op O,class T>
__device__ inline bool project(params<O,T>& p,int tile,int group,int& row,int& col) {
    int width=1+(p.n-1)/B,grid=width;
    if constexpr (O==op::qkv) grid+=2*(1+(p.v-1)/B);
    int height=1+(p.m-1)/B;
    auto pos=group==8?raster<8>(tile,height,grid):
             group==4?raster<4>(tile,height,grid):raster<1>(tile,height,grid);
    row=pos.m*B;
    bool value=false;
    if constexpr (O==op::qkv) {
        if (pos.n>=width) {
            pos.n-=width;
            int part=1+(p.v-1)/B;
            value=pos.n>=part;
            if (value) pos.n-=part;
            p.w=value?p.wv:p.wk;
            p.y=value?p.yv:p.yk;
            p.n=p.v;
        }
    }
    col=pos.n*B;
    return value;
}

// Place two matching 16-column fragments in each 32-column pair.
// Only the weights are permuted, using row addresses computed before the K loop.
template<op O,class T>
__device__ inline int source(const params<O,T>& p,int i) {
    if constexpr (paired<O>) {
        int u=i/32*16+i%16,side=i/16%2;
        if (u>=p.n/2) return p.n;
        if constexpr (gated<O>) return u+side*(p.n/2);
        else return p.sn ? u/p.half_d*(2*p.half_d)+u%p.half_d+side*p.half_d : 2*u+side;
    }
    return i;
}

template<bool Mask,class T>
__device__ inline void fetch(T* ptr,int i,int rows,int k,int start,T (&v)[8]) {
    if (!Mask || (i<rows && start<=k-8 && !(uintptr_t(ptr+size_t(i)*k+start)&15))) {
        __builtin_memcpy(v,__builtin_assume_aligned(ptr+size_t(i)*k+start,16),16);
    } else {
#pragma unroll
        for (int j=0;j<8;j++)
            v[j]=i<rows && start+j<k ? ptr[size_t(i)*k+start+j] : std::bit_cast<T>(uint16_t{0});
    }
    return;
}

template<int BM,int BN,int BK,bool Mask,bool Partial,op O,class T>
__global__ __launch_bounds__(BM==64?256:512)
void fused(params<O,T> p,int group,arch::f32x4* tmp,int splits) {
    constexpr int waves=BM==64?4:8,R=BM/(waves/2),C=BN/2,H=BK/32;
    constexpr bool ping=BK==32 && BM!=256;
    int row,col;
    bool value;
    if constexpr (BM==256) {
        auto pos=raster<4>(blockIdx.x,p.m/256,p.n/128);
        row=pos.m*256;
        col=pos.n*128;
        value=false;
    } else value=project<BM>(p,Partial?blockIdx.x/splits:blockIdx.x,group,row,col);
    int t=threadIdx.x,wr=warpid()/2,wc=warpid()%2;
    int wrow=source(p,col+t/4);
    int steps=1+(p.k-1)/BK;
    int first=0,last=steps;
    if constexpr (Partial) {
        int s=blockIdx.x%splits;
        first=int(int64_t(steps)*s/splits);
        last=int(int64_t(steps)*(s+1)/splits);
    }
    constexpr int slots=BM==256?1:2;
    __shared__ gd::panel<T> as[slots][BM/64],bs[slots][BN/64];
    gd::operand<BM,waves,true,T> x[H];
    gd::operand<BN,waves,true,T> y[H];
#ifdef KITTENS_GFX936
    rt_fl<R,C,kittens::detail::mmac_native_l> z;
#else
    rt_fl<R,C,col_l> z;
#endif
    zero(z);
    auto prefetch=[&](int step) {
#pragma unroll
        for (int h=0;h<H;h++) {
            int off=step*BK+32*h+8*(t%4);
            fetch<Mask>(p.x,row+t/4,p.m,p.k,off,x[h].data[0].values);
            if constexpr (BM==256)
                fetch<false>(p.x,row+128+t/4,p.m,p.k,off,x[h].data[1].values);
            fetch<Mask>(p.w,wrow,p.n,p.k,off,y[h].data[0].values);
        }
    };
    auto publish=[&](int slot) {
#pragma unroll
        for (int h=0;h<H;h++) {
            x[h].commit(as[slot+h]);
            y[h].commit(bs[slot+h]);
        }
    };
    auto consume=[&](int slot) {
        if constexpr (BM==256) {
#pragma unroll
            for (int h=0;h<2;h++) {
                rt<T,64,16> a,b;
                gd::read16(a,as[0][wr],h);
                gd::read16(b,bs[0][wc],h);
                kittens::detail::mma_accumulate(z,a,b,z);
                arch::schedule_boundary();
            }
        } else {
#pragma unroll
            for (int h=0;h<H;h++) {
                rt<T,R,32> a;
                rt<T,C,32> b;
                gd::fragment<R,BK>(a,as[slot+h],wr);
                gd::fragment<C,BK>(b,bs[slot+h],wc);
                kittens::detail::mma_accumulate(z,a,b,z);
                if (h+1<H) arch::schedule_boundary();
            }
        }
    };
    int slot=0;
    prefetch(first);
    publish(slot);
    __syncthreads();
    for (int i=first+1;i<last;i++) {
        prefetch(i);
        arch::schedule_boundary();
        consume(slot);
        arch::schedule_boundary();
        if constexpr (ping) slot^=1;
        else __syncthreads();
        publish(slot);
        __syncthreads();
    }
    consume(slot);
    if constexpr (Partial) {
#pragma unroll
        for (int j=0;j<4;j++)
            tmp[(blockIdx.x*4+j)*256+t]=std::bit_cast<arch::f32x4>(z.tiles[j/2][j%2].data);
    } else emit<Mask>(p,row+R*wr,col+C*wc,value,z,as);
    return;
}

// Preserve the native fragment order until the last split has been added.
template<op O,class T>
__global__ __launch_bounds__(256) void merge(params<O,T> p,const arch::f32x4* tmp,int splits) {
    int tile=blockIdx.x,row,col;
    bool value=project<64>(p,tile,1,row,col);
    gd::small_acc z;
#pragma unroll
    for (int j=0;j<4;j++) {
        arch::f32x4 sum{};
        for (int s=0;s<splits;s++) sum+=tmp[((tile*splits+s)*4+j)*256+threadIdx.x];
        __builtin_memcpy(z.tiles[j/2][j%2].data,&sum,16);
    }
    __shared__ float scratch[producer<O>?256:1];
    emit<true>(p,row+32*(warpid()/2),col+32*(warpid()%2),value,z,scratch);
    return;
}

template<int Threads=256>
__global__ __launch_bounds__(Threads) void rms_reduce(float* r,const float* part,int m,int n,float eps) {
    int a=blockIdx.x*(Threads/16)+threadIdx.x/16;
    if (a>=m) return;
    float x=0;
    for (int j=laneid()%16;j<1+(n-1)/16;j+=16) x+=part[size_t(j)*m+a];
    x=sum16(x);
    if (laneid()%16==0) r[a]=rsqrtf(x/n+eps);
    return;
}
} // namespace hk_gemm::epilogue::impl
