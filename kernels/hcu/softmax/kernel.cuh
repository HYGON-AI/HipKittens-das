// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops/rows.cuh"

namespace hk_ops::softmax {
namespace wide {
using namespace kittens;
using hk_ops::detail::packet;
using hk_ops::detail::row_args;

// The sum still sees every NaN. Either sign of a zero peak gives exp(0) = 1.
struct maximum {
    __device__ static float eval(float x, float y) { return fmaxf(x,y); }
};

template<class Op>
__device__ inline float wave_reduce(float x) {
    return kittens::detail::reduce4<Op>(kittens::detail::reduce16<Op>(x));
}

template<int I>
__device__ inline float wave_peak(const float (&a)[I]) {
    float m=a[0];
#pragma unroll
    for (int i=1; i<I-1; i+=2)
        asm("v_max3_f32 %0, %1, %2, %3" : "=v"(m) : "v"(m),"v"(a[i]),"v"(a[i+1]));
    return wave_reduce<maximum>(fmaxf(m,a[I-1]));
}

template<int I>
__device__ inline float exponentiate(float (&a)[I], float peak) {
    // Keep the 16-element reduction in natural units until the lane minimum
    // is known. This schedule keeps gfx938 register allocation stable in ops.
    constexpr float log2e=0x1.715476p0f;
    constexpr float before=I==16 ? 1.f : log2e;
    constexpr float after=I==16 ? log2e : 1.f;
#pragma unroll
    for (int i=0; i<I; ++i) a[i]=(a[i]-peak)*before;
    float low=a[0];
#pragma unroll
    for (int i=1; i<I-1; i+=2)
        asm("v_min3_f32 %0, %1, %2, %3" : "=v"(low) : "v"(low),"v"(a[i]),"v"(a[i+1]));
    // Move tiny results into the normal range for exp2, then scale back.
    if (fminf(low,a[I-1])*after < -126.f) {
#pragma unroll
        for (int i=0; i<I; ++i) {
            a[i]*=after;
            bool tiny=a[i] < -126.f;
            float z=__builtin_amdgcn_exp2f(tiny ? a[i]+64.f : a[i]);
            a[i]=tiny ? z*0x1p-64f : z;
        }
    } else {
#pragma unroll
        for (int i=0; i<I; ++i) a[i]=__builtin_amdgcn_exp2f(a[i]*after);
    }
    float sum=a[0];
#pragma unroll
    for (int i=1; i<I; ++i) sum+=a[i];
    return wave_reduce<base_ops::sum>(sum);
}

template<class T>
__device__ inline uint32_t finite_pair(float x, float y) {
    if constexpr (std::is_same_v<T,half>) return arch::fp16_pair_bits(x,y);
#ifdef KITTENS_GFX938
    return arch::bf16_pair_bits(x,y);
#else
    uint32_t a=std::bit_cast<uint32_t>(x), b=std::bit_cast<uint32_t>(y);
    a+=0x7fffu+((a>>16)&1u);
    b+=0x7fffu+((b>>16)&1u);
    return (a>>16) | (b&0xffff0000u);
#endif
}

template<int H, bool Full, class T, int I>
__device__ inline void load_packets(float (&a)[I], const T* x, int d, int tid) {
    using Raw=unsigned __attribute__((ext_vector_type(4)));
    Raw raw[I/8];
    // D is a multiple of 16. Redirect padding to the last in-bounds packet.
#pragma unroll
    for (int k=0; k<I/8; ++k) {
        int j=(k*H+tid)*8;
        const T* addr=x+(Full ? j : min(j,d-8));
        asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(raw[k]) : "v"(addr) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int k=0; k<I/8; ++k) {
        asm volatile("" : "+v"(raw[k]) :: "memory");
        packet<T,8> v;
        __builtin_memcpy(v.v,&raw[k],16);
#pragma unroll
        for (int i=0; i<8; ++i)
            a[k*8+i]=Full || (k*H+tid)*8<d ? v.get(i) : -__builtin_inff();
    }
    return;
}

template<class T, int Cap, int H, int P, bool Full>
__global__ __launch_bounds__(256) void wide_rows(row_args<T> g) {
    constexpr int I=Cap/H, W=H/64;
    static_assert(256%H==0 && H%64==0 && Cap%H==0 && I%8==0 && (P==1 || P==8));
    int tid=threadIdx.x%H;
    // H is a multiple of the wave size, so the team index is wave-uniform.
    int team=__builtin_amdgcn_readfirstlane(threadIdx.x/H);
    unsigned row=blockIdx.x*(blockDim.x/H)+team;
    bool valid=row<unsigned(g.rows);
    if constexpr (W==1) if (!valid) return;
    // Keep both waves of a missing team in the CTA until both barriers retire.
    size_t offset=size_t(valid ? row : 0)*g.d;
    const T* x=g.x+offset;
    float a[I];
    if constexpr (P==8) load_packets<H,Full>(a,x,g.d,tid);
    else {
#pragma unroll
        for (int i=0; i<I; ++i) {
            int j=i*H+tid;
            packet<T,1> v;
            v.read(x+(Full ? j : min(j,g.d-1)));
            a[i]=Full || j<g.d ? v.get(0) : -__builtin_inff();
        }
    }
    float peak=wave_peak(a), sum;
    if constexpr (W==1) sum=exponentiate(a,peak);
    else {
        // Separate wave slots let the next reduction start without a reuse fence.
        __shared__ float peaks[4], sums[4];
        int first=team*W;
        if (laneid()==0) peaks[warpid()]=peak;
        __syncthreads();
        peak=peaks[first];
#pragma unroll
        for (int w=1; w<W; ++w) peak=fmaxf(peak,peaks[first+w]);
        sum=exponentiate(a,peak);
        if (laneid()==0) sums[warpid()]=sum;
        __syncthreads();
        sum=sums[first];
#pragma unroll
        for (int w=1; w<W; ++w) sum+=sums[first+w];
        if (!valid) return;
    }

    T* out=g.out+offset;
    float scale=1.f/sum;
    if (!__builtin_isfinite(scale)) {
        T nan=base_types::convertor<T,float>::convert(__builtin_nanf(""));
#pragma unroll
        for (int k=0; k<I/P; ++k) {
            int j=(k*H+tid)*P;
            if (Full || j<g.d) {
                packet<T,P> v;
#pragma unroll
                for (int i=0; i<P; ++i) v.v[i]=nan;
                v.write(out+j);
            }
        }
        return;
    }
    if constexpr (P==8) {
#pragma unroll
        for (int k=0; k<I/8; ++k) {
            int j=(k*H+tid)*8;
            if (Full || j<g.d) {
                packet<T,8> v;
#pragma unroll
                for (int i=0; i<8; i+=2) {
                    uint32_t bits=finite_pair<T>(a[k*8+i]*scale,a[k*8+i+1]*scale);
                    __builtin_memcpy(v.v+i,&bits,4);
                }
                v.write(out+j);
            }
        }
    } else {
        // Paired rounding still applies to the two strided scalar stores.
#pragma unroll
        for (int i=0; i<I; i+=2) {
            int j=i*H+tid;
            uint32_t bits=finite_pair<T>(a[i]*scale,a[i+1]*scale);
            if (Full || j<g.d) out[j]=std::bit_cast<T>(uint16_t(bits));
            if (Full || j+H<g.d) out[j+H]=std::bit_cast<T>(uint16_t(bits>>16));
        }
    }
    return;
}

template<int Cap, int H, int P, bool Full, class T>
inline void submit(row_args<T> g, hipStream_t stream) {
    constexpr int rows=256/H;
    unsigned blocks=(unsigned(g.rows)+rows-1)/rows;
    wide_rows<T,Cap,H,P,Full><<<blocks,256,0,stream>>>(g);
    return;
}

template<int Cap, int H, int P=8, class T>
inline void dispatch(row_args<T> g, hipStream_t stream) {
    if (g.d==Cap) return submit<Cap,H,P,true>(g,stream);
    return submit<Cap,H,P,false>(g,stream);
}
} // namespace wide

template<class T>
inline void launch(tensor<T> x, tensor<T> out, hipStream_t stream=nullptr) {
    detail::require(x.rank()>=2 && x.matches(out),"softmax expects matching rank 2 to 4");
    int d=x.cols();
    detail::require(d%16==0 && d<=4096,"softmax D must be a multiple of 16 up to 4096");
    bool vector=detail::validate<T>(stream,{x},{out});
    detail::row_args<T> g{x.data(),nullptr,nullptr,nullptr,out.data(),nullptr,x.rows(),d,0};
    using detail::submit;
    if (vector) {
        if (d<=128) submit<true,16,8,8>(g,4,stream);
        else if (d<512) submit<true,64,8,8>(g,4,stream);
        else if (d==512) wide::submit<512,64,8,true>(g,stream);
        else if (d<=1024) wide::dispatch<1024,64>(g,stream);
        else if (d<=2048) wide::dispatch<2048,64>(g,stream);
#ifdef KITTENS_GFX938
        else wide::dispatch<4096,128>(g,stream);
#else
        else if (d<=3072) wide::submit<4096,128,8,false>(g,stream);
        else wide::dispatch<4096,256>(g,stream);
#endif
    } else {
        if (d<=128) submit<true,16,8,1>(g,4,stream);
        else if (d<=512) submit<true,64,8,1>(g,4,stream);
        else if (d<=1024) submit<true,64,16,1>(g,1,stream);
        else if (d<=2048) submit<true,64,32,1>(g,1,stream);
        else wide::dispatch<4096,256,1>(g,stream);
    }
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::softmax
