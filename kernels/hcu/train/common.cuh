// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <algorithm>
#include <atomic>
#include <bit>
#include <stdexcept>
#include <array>
#include <climits>
#include <cmath>
#include <span>
#include <string_view>

namespace hk_train {
namespace detail {
inline void require(bool ok,const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
    return;
}
using namespace kittens;
template<class T> concept narrow = std::is_same_v<T,bf16> || std::is_same_v<T,half>;

struct storage {
    void* ptr=nullptr;
    int rank=0, d[4]{};
    size_t bytes=0, stride=0;
    template<class T> T* as() const { return static_cast<T*>(ptr); }
    bool same(const storage& b) const {
        return rank==b.rank && std::equal(d,d+rank,b.d);
    }
    bool dense() const { return !rank || d[0]==1 || stride==inner(); }
    size_t inner() const {
        size_t n=1;
        for (int i=1;i<rank;++i) n*=d[i];
        return n;
    }
    bool matches(std::initializer_list<int> dims) const {
        return int(dims.size())==rank && std::equal(dims.begin(),dims.end(),d);
    }
    bool disjoint(const storage& x) const {
        return !bytes || !x.bytes || uintptr_t(ptr)+bytes<=uintptr_t(x.ptr) ||
               uintptr_t(x.ptr)+x.bytes<=uintptr_t(ptr);
    }
    void check(int dev) const {
        if (!bytes) return;
        hipPointerAttribute_t a{};
        require(hipPointerGetAttributes(&a,ptr)==hipSuccess &&
                a.type==hipMemoryTypeDevice && a.device==dev,"wrong device allocation");
        hipDeviceptr_t base{};
        size_t n=0;
        HK_CHECK(hipMemGetAddressRange(&base,&n,ptr));
        require(uintptr_t(ptr)>=uintptr_t(base) && uintptr_t(ptr)-uintptr_t(base)<=n &&
                bytes<=n-(uintptr_t(ptr)-uintptr_t(base)),"allocation too small");
        return;
    }
};
} // namespace detail

// Only the outer stride can vary. A stride of zero denotes broadcast.
template<class T> class view {
    detail::storage x;
public:
    view()=default;
    view(T* data,std::span<const int64_t> shape,int64_t stride=-1) {
        using detail::require;
        require(!shape.empty() && shape.size()<=4,"expected rank 1 to 4");
        x.rank=int(shape.size());
        size_t n=sizeof(T);
        for (int i=x.rank-1;i>=0;--i) {
            int64_t u=shape[i];
            require(u>0 && u<=INT_MAX && (!u || n<=size_t(INT64_MAX/u)),"expected positive, addressable tensor extents");
            x.d[i]=int(u);
            n*=u;
        }
        size_t inner=x.inner();
        require(stride>=-1 && (stride<=0 || size_t(stride)>=inner),"short leading stride");
        x.stride=stride==-1 ? inner : size_t(stride);
        require(!x.stride || size_t(x.d[0]-1)<=(size_t(INT64_MAX)/sizeof(T)-inner)/x.stride,
                "stride exceeds address range");
        n=(inner+x.stride*(x.d[0]-1))*sizeof(T);
        require(!n || (data && uintptr_t(data)%alignof(T)==0 && uintptr_t(data)<=UINTPTR_MAX-n),
                "invalid tensor address");
        x.ptr=data;
        x.bytes=n;
    }
    view(T* data,std::initializer_list<int64_t> shape,int64_t stride=-1)
        : view(data,std::span<const int64_t>(shape),stride) {}
    const detail::storage& get() const { return x; }
};

namespace detail {
inline int units(int device) {
    static std::atomic<int> cache[16]{};
    if (unsigned(device)<16) {
        int n=cache[device].load(std::memory_order_relaxed);
        if (n) return n;
    }
    hipDeviceProp_t prop{};
    HK_CHECK(hipGetDeviceProperties(&prop,device));
    std::string_view name=prop.gcnArchName;
    require(name.substr(0,name.find(':'))==arch::target && prop.warpSize==64 &&
            prop.multiProcessorCount>0,"expected matching Wave64 device");
    if (unsigned(device)<16) cache[device].store(prop.multiProcessorCount,std::memory_order_relaxed);
    return prop.multiProcessorCount;
}

using buffers=std::initializer_list<storage>;
inline void check_aliases(buffers reads,buffers writes) {
    for (const auto& y:writes) {
        for (const auto& x:reads) require(x.disjoint(y),"output overlaps input");
        for (const auto& z:writes) if (&z!=&y) require(z.disjoint(y),"outputs overlap");
    }
    return;
}

inline void check(hipStream_t stream,std::initializer_list<storage> reads,
                  std::initializer_list<storage> writes) {
    int dev;
    HK_CHECK(hipGetDevice(&dev));
    if (stream) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(stream,&owner));
        require(owner==dev,"stream device mismatch");
    }
    units(dev);
    for (auto& x:reads) x.check(dev);
    for (auto& y:writes) y.check(dev);
    check_aliases(reads,writes);
    return;
}

// Public launches validate the stream and the full range of every allocation.
// The extension can also launch with a verified tensor device and current stream.
struct launch_context {
    hipStream_t stream;
    int managed_device=-1;

    void validate(buffers reads,buffers writes) const {
        if (managed_device<0) check(stream,reads,writes);
        else {
            units(managed_device);
            check_aliases(reads,writes);
        }
        return;
    }
};

template<class T> __device__ inline T cast(float x) {
    if constexpr (std::is_same_v<T,float>) return x;
    asm volatile("" : "+v"(x));
    return base_types::convertor<T,float>::convert(x);
}

__device__ inline float silu(float x) {
    constexpr float log2e=1.4426950408889634f;
    float y=x < -80.f ? (x*0x1p-64f)*__builtin_amdgcn_exp2f(x*log2e+64.f)
                      : x*__builtin_amdgcn_rcpf(1.f+__builtin_amdgcn_exp2f(-x*log2e));
    asm volatile("" : "+v"(y));
    return __builtin_copysignf(y,x);
}
__device__ inline float exp_negative(float x) {
    float u=x*1.4426950408889634f;
    return u < -126.f ? __builtin_amdgcn_exp2f(u+64.f)*0x1p-64f : __builtin_amdgcn_exp2f(u);
}

template<class T,int N=16/sizeof(T)> struct alignas(N*sizeof(T)) vec { T v[N]; };
template<class T,int N=16/sizeof(T)>
__device__ inline vec<T,N> load(const T* p) {
    vec<T,N> v;
    __builtin_memcpy(&v,__builtin_assume_aligned(p,sizeof(v)),sizeof(v));
    return v;
}
template<class T,int N>
__device__ inline void store(T* p,vec<T,N> v) {
    __builtin_memcpy(__builtin_assume_aligned(p,sizeof(v)),&v,sizeof(v));
    return;
}
inline void dense(buffers xs) {
    for (auto x:xs) require(x.dense(),"expected contiguous tensors");
    return;
}
inline int grid(size_t n) { return int(std::min<size_t>(n,65535)); }
} // namespace detail
} // namespace hk_train
