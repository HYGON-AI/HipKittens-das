// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "OCP FP8 training requires KITTENS_GFX938"
#else
#include "kernel.cuh"

namespace hk_train {
namespace detail {
// In either orientation a half wave spans two rows of sixteen packets.
// A bank is the XOR of both packet IDs and the parity of the two offsets.
// The high address retains the row and the remaining two column bits.
__device__ inline int slot(int r,int c) {
    return (r*4+(c%8)/2)*32+((r>>3)^(c>>3))+16*((r^c)&1);
}

template<narrow T>
__device__ inline vec<T,8> read8(const T* x,size_t i,size_t j,size_t m,size_t n) {
    vec<T,8> v{};
    if (i<m && j<n) {
        const T* p=x+i*n+j;
        if (!(uintptr_t(p)&15) && j+8<=n) v=load<T,8>(p);
        else {
#pragma unroll
            for (int k=0;k<8;++k) v.v[k]=j+k<n ? p[k] : T(0.f);
        }
    }
    return v;
}
template<fp8_value F>
__device__ inline void quant_row(float (&v)[8],F* dst,size_t row,size_t col,size_t m,size_t n,
                                 float* scales,size_t group,const float* tensor) {
    float peak=0;
#pragma unroll
    for (int i=0;i<8;++i)
        if (__builtin_isfinite(v[i])) peak=fmaxf(peak,fabsf(v[i]));
    constexpr float limit=std::is_same_v<F,bf8> ? 57344.f : 448.f;
    peak=reduce<true,16>(peak);
    if (row>=m || col>=n) return;
    float s=tensor ? *tensor : (peak>0 ? fmaxf(peak/limit,0x1p-126f) : 1.f);
    if (scales && col%128==0 && (!tensor || (!row && !col)))
        scales[tensor ? 0 : row*((n+127)/128)+group]=s;
    vec<F,8> q;
#pragma unroll
    for (int i=0;i<8;++i) q.v[i]=arch::encode_fp8<F,true>(v[i]/s);
    F* p=dst+row*n+col;
    if (!(uintptr_t(p)&7) && col+8<=n) store(p,q);
    else {
#pragma unroll
        for (int i=0;i<8;++i) if (col+i<n) p[i]=q.v[i];
    }
    return;
}

template<narrow T,fp8_value F>
__global__ __launch_bounds__(512,1) void dual(const T* x,F* y,F* yt,float* sy,float* st,
                                              size_t m,size_t n,const float* tensor) {
    __shared__ volatile float buffer[128*128];
    int a=threadIdx.x/16,b=threadIdx.x%16*8;
    size_t cols=(n+127)/128;
    for (size_t t=blockIdx.x;t<cols*((m+127)/128);t+=gridDim.x) {
        size_t r=t/cols*128,c=t%cols*128;
        __syncthreads();
#pragma unroll 1
        for (int i=a;i<128;i+=32) {
            auto w=read8(x,r+i,c+b,m,n);
            float v[8];
#pragma unroll
            for (int j=0;j<8;++j) {
                v[j]=float(w.v[j]);
                buffer[slot(i,b+j)]=v[j];
            }
            quant_row(v,y,r+i,c+b,m,n,sy,c/128,tensor);
        }
        __syncthreads();
#pragma unroll 1
        for (int i=a;i<128;i+=32) {
            float v[8];
#pragma unroll
            for (int j=0;j<8;++j) v[j]=buffer[slot(b+j,i)];
            quant_row(v,yt,c+i,r+b,n,m,st,r/128,tensor);
        }
    }
    return;
}

template<bool TensorScale,fp8_value F>
__device__ inline void quant_full(float (&v)[8],F* dst,size_t row,size_t col,size_t n,
                                  float* scales,size_t group,float s) {
    if constexpr (!TensorScale) {
        float peak=0;
#pragma unroll
        for (int j=0;j<8;++j)
            if (__builtin_isfinite(v[j])) peak=fmaxf(peak,fabsf(v[j]));
        peak=reduce<true,16>(peak);
        constexpr float cap=std::is_same_v<F,bf8> ? 57344.f : 448.f;
        s=peak>0 ? fmaxf(peak/cap,0x1p-126f) : 1.f;
        if (col%128==0) scales[row*(n/128)+group]=s;
    }
    using bytes=unsigned char __attribute__((ext_vector_type(8)));
    bytes result{};
#pragma unroll
    for (int j=0;j<8;++j) result[j]=arch::encode_fp8<F,true>(v[j]/s).bits;
    __builtin_memcpy(__builtin_assume_aligned(dst+row*n+col,8),&result,8);
    return;
}

// An aligned tile keeps two adjacent values in each LDS word.
// The transposed readers in adjacent half waves request identical
// addresses (broadcast), while each packet selects a distinct bank.
__device__ inline int packed_slot(int r,int c) {
    return (r*2+(c%8)/4)*32+((r>>3)^(c>>3))+16*((r^(c>>1))&1);
}

template<narrow T,fp8_value F,bool TensorScale>
__global__ __launch_bounds__(512,1) void dual_full(const T* x,F* y,F* yt,float* sy,float* st,
                                                  size_t m,size_t n,const float* tensor) {
    float scale=1;
    if constexpr (TensorScale) {
        scale=*tensor;
        if (!blockIdx.x && !threadIdx.x) {
            if (sy) *sy=scale;
            *st=scale;
        }
    }
    __shared__ volatile unsigned buffer[128*64];
    int a=threadIdx.x/16,b=threadIdx.x%16*8;
    size_t cols=n/128;
    constexpr int NT=512,L=2048/NT;
    for (size_t t=blockIdx.x;t<cols*(m/128);t+=gridDim.x) {
        size_t r=t/cols*128,c=t%cols*128;
        packet batch[L];
#pragma unroll
        for (int h=0;h<L;++h) __builtin_memcpy(&batch[h],__builtin_assume_aligned(x+(r+a+h*NT/16)*n+c+b,16),16);
        __syncthreads();
#pragma unroll
        for (int h=0;h<L;++h) {
            int i=a+h*NT/16;
            auto w=batch[h];
#pragma unroll
            for (int j=0;j<4;++j) buffer[packed_slot(i,b+2*j)]=w[j];
        }
#pragma unroll
        for (int h=0;h<L;++h) {
            float v[8];
#pragma unroll
            for (int j=0;j<8;++j) v[j]=float(__builtin_bit_cast(T,uint16_t(batch[h][j/2]>>(16*(j%2)))));
            quant_full<TensorScale>(v,y,r+a+h*NT/16,c+b,n,sy,c/128,scale);
        }
        __syncthreads();
#pragma unroll 1
        for (int h=0;h<L;++h) {
            int i=a+h*NT/16;
            float v[8];
#pragma unroll
            for (int j=0;j<8;++j) {
                uint16_t w=uint16_t(buffer[packed_slot(b+j,i)]>>((i&1)*16));
                v[j]=float(__builtin_bit_cast(T,w));
            }
            quant_full<TensorScale>(v,yt,c+i,r+b,m,st,r/128,scale);
        }
    }
    return;
}

// The bit pattern of a finite nonnegative peak is an ordered unsigned
// integer. Keep it in the caller's scale slot until every CTA has retired.
template<int=0> __global__ void clear_peak(float* s) {
    *s=0;
    return;
}
template<narrow T>
__global__ void peak_scale(const T* x,size_t n,float* s) {
    __shared__ float top[4];
    float peak=0;
    size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    size_t stride=gridDim.x*256;
    if (!(uintptr_t(x)&15)) {
        for (size_t t=i;t<n/8;t+=stride) {
            auto v=load<T,8>(x+t*8);
#pragma unroll
            for (int j=0;j<8;++j) {
                float a=fabsf(float(v.v[j]));
                if (__builtin_isfinite(a)) peak=fmaxf(peak,a);
            }
        }
        i+=n/8*8;
    }
    for (;i<n;i+=stride) {
        float v=fabsf(float(x[i]));
        if (__builtin_isfinite(v)) peak=fmaxf(peak,v);
    }
    peak=reduce<true>(peak);
    if (!laneid()) top[threadIdx.x/64]=peak;
    __syncthreads();
    if (threadIdx.x<4) {
        peak=reduce<true,4>(top[threadIdx.x]);
        if (!threadIdx.x) atomicMax(reinterpret_cast<unsigned*>(s),__float_as_uint(peak));
    }
    return;
}
template<int=0> __global__ void finalize_peak(float* s,float limit) {
    float peak=*s;
    *s=peak>0 ? fmaxf(peak/limit,0x1p-126f) : 1.f;
    return;
}

template<narrow T,fp8_value F>
inline void quantize(view<T> input,view<F> y,view<F> yt,view<float> sy,view<float> st,
                     scaling mode,view<float> known,launch_context ctx) {
    auto x=input.get(),o=y.get(),t=yt.get(),a=sy.get(),b=st.get(),s=known.get();
    int m=x.d[0],n=x.d[1],mg=(m+127u)/128,ng=(n+127u)/128;
    dense({x,o,t,a,b,s});
    require(x.rank==2 && o.same(x) && t.matches({n,m}),"bad quantization views");
    if (mode==scaling::tensor)
        require(a.matches({1}) && b.matches({1}) && (!s.rank || s.matches({1})),"expected tensor scales");
    else require(mode==scaling::block128 && a.matches({m,ng}) && b.matches({n,mg}) &&
                 !s.rank,"bad block scales");
    ctx.validate({x,s},{o,t,a,b});
    auto src=x.template as<T>();
    const float* scale=s.as<float>();
    bool compute=mode==scaling::tensor && !scale;
    if (compute) {
        size_t count=size_t(m)*n;
        int blocks=int(std::min<size_t>((count+2047)/2048,288));
        auto p=a.as<float>();
        clear_peak<><<<1,1,0,ctx.stream>>>(p);
        HK_CHECK(hipGetLastError());
        peak_scale<<<blocks,256,0,ctx.stream>>>(src,count,p);
        HK_CHECK(hipGetLastError());
        finalize_peak<><<<1,1,0,ctx.stream>>>(p,std::is_same_v<F,bf8> ? 57344.f : 448.f);
        HK_CHECK(hipGetLastError());
        scale=p;
    }
    if (m%128==0 && n%128==0 && !(uintptr_t(src)&15) &&
        !((uintptr_t(o.ptr)|uintptr_t(t.ptr))&7)) {
        auto full=[&]<bool TensorScale>() {
            dual_full<T,F,TensorScale><<<grid(size_t(mg)*ng),512,0,ctx.stream>>>(
                src,o.template as<F>(),t.template as<F>(),compute ? nullptr : a.as<float>(),
                b.as<float>(),m,n,scale);
            return;
        };
        if (scale) full.template operator()<true>();
        else full.template operator()<false>();
        HK_CHECK(hipGetLastError());
        return;
    }
    dual<<<grid(size_t(mg)*ng),512,0,ctx.stream>>>(src,o.template as<F>(),t.template as<F>(),
        compute ? nullptr : a.as<float>(),b.as<float>(),m,n,scale);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail

template<detail::narrow T,kittens::fp8_value F>
inline void quantize_transpose_fp8(view<T> x,view<F> y,view<F> yt,view<float> sy,view<float> st,
                                   scaling mode=scaling::block128,view<float> known={},hipStream_t stream=nullptr) {
    detail::quantize(x,y,yt,sy,st,mode,known,{stream});
    return;
}

template<kittens::fp8_value A,kittens::fp8_value B,detail::real D>
inline void gemm_fp8(view<A> a,view<B> b,view<D> out,order op,scales s,hipStream_t st=nullptr) {
    detail::product(a,b,out,op,s,{st});
    return;
}
} // namespace hk_train
#endif
