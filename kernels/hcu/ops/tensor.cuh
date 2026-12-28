// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <initializer_list>
#include <span>
#include <string_view>

namespace hk_ops {
namespace detail {
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
    return;
}
} // namespace detail

// Non-owning dense view. The default constructor represents an omitted argument.
template<class T>
class tensor {
    static_assert(std::is_same_v<T,kittens::bf16> || std::is_same_v<T,kittens::half> ||
                  std::is_same_v<T,float>);
    T* ptr_ = nullptr;
    std::array<int,4> shape_{};
    int rank_ = 0;
    size_t size_ = 0;

public:
    tensor() = default;
    tensor(T* ptr, std::span<const int64_t> sizes, std::span<const int64_t> strides = {})
        : ptr_(ptr), size_(1) {
        using detail::require;
        require(ptr && uintptr_t(ptr)%alignof(T)==0,"null or misaligned tensor pointer");
        require(!sizes.empty() && sizes.size()<=4,"expected rank 1 to 4");
        require(strides.empty() || strides.size()==sizes.size(),"stride rank mismatch");
        rank_=int(sizes.size());
        for (int i=rank_-1; i>=0; --i) {
            require(sizes[i]>0 && sizes[i]<=INT_MAX,"invalid dimension");
            require(strides.empty() || sizes[i]==1 || strides[i]==int64_t(size_),
                    "expected contiguous tensor");
            shape_[i]=int(sizes[i]);
            require(size_<=size_t(INT64_MAX)/sizeof(T)/sizes[i],"tensor size overflow");
            size_*=sizes[i];
        }
        require(size_/cols()<=INT_MAX && address()<=UINTPTR_MAX-bytes(),"tensor too large");
    }
    tensor(T* ptr, std::initializer_list<int64_t> sizes, std::initializer_list<int64_t> strides = {})
        : tensor(ptr,std::span<const int64_t>(sizes),std::span<const int64_t>(strides)) {}
    T* data() const { return ptr_; }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(ptr_); }
    size_t bytes() const { return size_*sizeof(T); }
    int rank() const { return rank_; }
    int cols() const { return rank_ ? shape_[rank_-1] : 0; }
    int rows() const { return rank_ ? int(size_/cols()) : 0; }
    int dim(int axis) const { return shape_.at(axis); }
    explicit operator bool() const { return ptr_!=nullptr; }
    bool matches(const tensor& x) const { return shape_==x.shape_; }
};

namespace detail {
// A positive entry certifies that this device passed both architecture checks.
// Pointer bounds, stream ownership and aliasing are always checked per call.
inline int checked_cu(int device) {
    static std::atomic<int> units[16]{};
    if (unsigned(device)<16) {
        int cu=units[device].load(std::memory_order_acquire);
        if (cu>0) return cu;
    }
    hipDeviceProp_t prop{};
    HK_CHECK(hipGetDeviceProperties(&prop,device));
    std::string_view arch=prop.gcnArchName;
    require(arch.substr(0,arch.find(':'))==kittens::arch::target && prop.warpSize==64,
            "device architecture mismatch");
    int cu=prop.multiProcessorCount;
    require(cu>0,"invalid compute unit count");
    if (unsigned(device)<16) units[device].store(cu,std::memory_order_release);
    return cu;
}

template<class T>
inline bool validate(hipStream_t stream, std::initializer_list<tensor<T>> inputs,
                     std::initializer_list<tensor<T>> outputs, tensor<float> lse={}, int device=-1) {
    static_assert(!std::is_same_v<T,float>,"FP32 is reserved for attention LSE");
    if (device<0) HK_CHECK(hipGetDevice(&device));
    if (stream) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(stream,&owner));
        require(owner==device,"stream device mismatch");
    }
    (void)checked_cu(device);
    bool aligned=true;
    auto check=[&](const auto& t) {
        if (!t) return;
        hipPointerAttribute_t attr{};
        HK_CHECK(hipPointerGetAttributes(&attr,t.data()));
        require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected same GPU storage");
        hipDeviceptr_t base{};
        size_t bytes;
        HK_CHECK(hipMemGetAddressRange(&base,&bytes,t.data()));
        require(t.bytes()<=bytes && t.address()-uintptr_t(base)<=bytes-t.bytes(),
                "tensor exceeds allocation");
        aligned &= t.address()%16==0;
        return;
    };
    for (auto& x : inputs) check(x);
    for (auto& y : outputs) check(y);
    check(lse);
    auto separate=[](auto& a, auto& b) {
        require(!a || !b || a.address()+a.bytes()<=b.address() ||
                b.address()+b.bytes()<=a.address(),"output buffers must not overlap");
        return;
    };
    for (auto& y : outputs) {
        for (auto& x : inputs) separate(x,y);
        for (auto& z : outputs) if (&z!=&y) separate(z,y);
    }
    for (auto& x : inputs) separate(x,lse);
    for (auto& y : outputs) separate(y,lse);
    return aligned;
}
} // namespace detail
} // namespace hk_ops

namespace hk_ops::detail {
using namespace kittens;

template<class T, int P>
struct alignas(P*sizeof(T)) packet {
    T v[P];

    __device__ void read(const T* p) {
        __builtin_memcpy(v,__builtin_assume_aligned(p,P*sizeof(T)),P*sizeof(T));
        return;
    }
    __device__ void write(T* p) const {
        __builtin_memcpy(__builtin_assume_aligned(p,P*sizeof(T)),v,P*sizeof(T));
        return;
    }
    __device__ float get(int j) const { return base_types::convertor<float,T>::convert(v[j]); }
    __device__ void set(int j, float x) {
        v[j] = base_types::convertor<T,float>::convert(x);
        return;
    }
};
} // namespace hk_ops::detail
