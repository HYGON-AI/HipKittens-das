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

namespace hk_moe {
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
    size_t bytes=0;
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

// A contiguous allocation. Scale layout is specified separately.
template<class T> class view {
    detail::storage x;
public:
    view()=default;
    view(T* data,std::span<const int64_t> shape) {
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
        require(!n || (data && uintptr_t(data)%alignof(T)==0 && uintptr_t(data)<=UINTPTR_MAX-n),
                "invalid tensor address");
        x.ptr=data;
        x.bytes=n;
    }
    view(T* data,std::initializer_list<int64_t> shape)
        : view(data,std::span<const int64_t>(shape)) {}
    const detail::storage& get() const { return x; }
};

enum class scaling { none, tensor, row, block128, group128 };
struct scales {
    view<float> a{}, w{};
    scaling mode=scaling::none;
    bool column_a=false;
};
enum class routing { softmax, sigmoid };
struct router {
    routing mode=routing::softmax;
    bool renormalize=false;
    float factor=1.f;
    view<float> bias{};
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

template<class T> concept payload=narrow<T> || std::is_same_v<T,int8>
#ifdef KITTENS_GFX938
    || fp8_value<T>
#endif
    ;
template<class T> __device__ inline T cast(float x) {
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

inline int grid(size_t n) { return int(std::min<size_t>(n,65535)); }
} // namespace detail
} // namespace hk_moe
