// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_moe::detail {
// A wave scans routing slots in order. Popcount of lower lanes gives a
// stable local rank. The count of valid smaller IDs gives the base offset.
// The output map itself holds local ranks until the next kernel.
template<int Waves=2>
__global__ __launch_bounds__(64*Waves)
void rank_rows(const int* ids,int* offsets,int* map,int e,int rows) {
    int l=laneid();
    for (int64_t expert=blockIdx.x*Waves+warpid();expert<e;expert+=gridDim.x*Waves) {
        int lower=0,rank=0;
        for (int64_t base=0;base<rows;base+=64) {
            int64_t i=base+l;
            int id=i<rows ? ids[i] : -1;
            auto match=__ballot(id==expert);
            lower+=__popcll(__ballot(unsigned(id)<unsigned(expert)));
            if (id==expert) map[i]=rank+__popcll(match&((1ull<<l)-1));
            rank+=__popcll(match);
        }
        if (l==0) {
            offsets[expert]=lower;
            if (expert==e-1) offsets[e]=lower+rank;
        }
    }
    return;
}

// Only lane zero reads a temporary rank. Its broadcast happens before
// replacing that rank with the absolute destination row.
using packet=unsigned __attribute__((ext_vector_type(4)));
template<int Waves=2>
__global__ __launch_bounds__(64*Waves)
void scatter(const unsigned char* x,const int* ids,const int* offsets,int* map,
             unsigned char* y,int e,int k,int rows,size_t bytes) {
    int l=laneid();
    for (int64_t i=blockIdx.x*Waves+warpid();i<rows;i+=gridDim.x*Waves) {
        int id=ids[i];
        if (unsigned(id)>=unsigned(e)) {
            if (!l) map[i]=-1;
            continue;
        }
        int r=(l==0 ? map[i] : 0);
        int dst=__shfl(r,0,64)+offsets[id];
        if (!l) map[i]=dst;
        auto src=x+(i/k)*bytes;
        auto out=y+size_t(dst)*bytes;
        if (!((uintptr_t(src)|uintptr_t(out)|bytes)&15)) {
            for (size_t j=16*l;j<bytes;j+=1024) {
                packet v;
                __builtin_memcpy(&v,__builtin_assume_aligned(src+j,16),16);
                __builtin_memcpy(__builtin_assume_aligned(out+j,16),&v,16);
            }
        } else {
            for (size_t j=l;j<bytes;j+=64) out[j]=src[j];
        }
    }
    return;
}

template<class T,bool Vector>
__global__ __launch_bounds__(256)
void merge(const T* x,const int* map,const float* weights,T* out,int m,int k,int d,size_t size) {
    constexpr int width=Vector ? 8 : 1;
    for (size_t i=blockIdx.x*256+threadIdx.x;i<size;i+=gridDim.x*256) {
        size_t row=i/(d/width),col=i*width-row*d;
        float acc[width]{};
        for (int j=0;j<k;++j) {
            int src=map[row*k+j];
            if (unsigned(src)>=unsigned(m)) continue;
            float w=weights[row*k+j];
            auto ptr=x+size_t(src)*d+col;
            T v[width];
            if constexpr (Vector) __builtin_memcpy(v,__builtin_assume_aligned(ptr,16),16);
            else v[0]=*ptr;
#pragma unroll
            for (int u=0;u<width;++u) acc[u]=__builtin_fmaf(float(v[u]),w,acc[u]);
        }
        T a[width];
#pragma unroll
        for (int u=0;u<width;++u) a[u]=cast<T>(acc[u]);
        if constexpr (Vector) __builtin_memcpy(__builtin_assume_aligned(out+i*width,16),a,16);
        else out[i]=a[0];
    }
    return;
}
} // namespace hk_moe::detail

namespace hk_moe {
template<detail::payload T>
inline void permute(view<T> hidden,view<int> ids,view<T> permuted,view<int> offsets,
                    view<int> map,hipStream_t st=nullptr) {
    auto x=hidden.get(),i=ids.get(),y=permuted.get(),o=offsets.get(),r=map.get();
    int t=x.d[0],d=x.d[1],k=i.d[1],e=o.d[0]-1;
    detail::require(x.rank==2 && i.matches({t,k}) && r.matches({t,k}) && o.rank==1 && e>0 &&
                    y.rank==2 && y.d[1]==d && int64_t(t)*k<=y.d[0],"expected [T,D], ids/map[T,K], [M>=T*K,D], offsets[E+1]");
    detail::check(st,{x,i},{y,o,r});
    auto src=static_cast<int*>(i.ptr),dst=static_cast<int*>(r.ptr),prefix=static_cast<int*>(o.ptr);
    detail::rank_rows<><<<detail::grid((e+1)/2),128,0,st>>>(src,prefix,dst,e,t*k);
    HK_CHECK(hipGetLastError());
    detail::scatter<><<<detail::grid((size_t(t)*k+1)/2),128,0,st>>>(
        static_cast<const unsigned char*>(x.ptr),src,prefix,dst,static_cast<unsigned char*>(y.ptr),
        e,k,t*k,size_t(d)*sizeof(T));
    HK_CHECK(hipGetLastError());
    return;
}

template<detail::narrow T>
inline void unpermute(view<T> experts,view<int> map,view<float> weights,view<T> out,hipStream_t st=nullptr) {
    auto x=experts.get(),r=map.get(),w=weights.get(),y=out.get();
    int t=y.d[0],d=y.d[1],k=r.d[1];
    detail::require(x.rank==2 && x.d[1]==d && y.rank==2 && r.matches({t,k}) && w.matches({t,k}),
                    "expected [M,D], map/weights[T,K], [T,D]");
    detail::check(st,{x,r,w},{y});
    auto run=[&]<bool V>() {
        size_t count=size_t(t)*d/(V ? 8 : 1);
        detail::merge<T,V><<<detail::grid((count+255)/256),256,0,st>>>(static_cast<T*>(x.ptr),
            static_cast<int*>(r.ptr),static_cast<float*>(w.ptr),static_cast<T*>(y.ptr),x.d[0],k,d,count);
    };
    if (!((uintptr_t(x.ptr)|uintptr_t(y.ptr)|size_t(d)*2)&15)) run.template operator()<true>();
    else run.template operator()<false>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_moe
