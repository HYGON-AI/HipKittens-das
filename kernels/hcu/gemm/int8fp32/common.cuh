// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <atomic>
#include <climits>
#include <string_view>

namespace hk_int8 {
using namespace kittens;
template<class T> using matrix = gl<T,-1,-1,-1,-1>;
enum class group_k : int { k128=128, k128_col_a=129 };

namespace detail {
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
    return;
}

struct span {
    uintptr_t begin, end;
    template<class T> explicit span(matrix<T> x) {
        require(x.batch()==1 && x.depth()==1 && x.rows()>0 && x.cols()>0,
                "expected positive matrix dimensions");
        begin=reinterpret_cast<uintptr_t>(x.raw_ptr);
        const size_t bytes=size_t(x.rows())*x.cols()*sizeof(T);
        require(begin && begin%alignof(T)==0 && begin<=UINTPTR_MAX-bytes,
                "invalid matrix address");
        end=begin+bytes;
    }
    void check_device(int device) const {
        auto ptr=reinterpret_cast<void*>(begin);
        hipPointerAttribute_t attr{};
        HK_CHECK(hipPointerGetAttributes(&attr,ptr));
        require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected same device storage");
        hipDeviceptr_t base{};
        size_t bytes;
        HK_CHECK(hipMemGetAddressRange(&base,&bytes,ptr));
        require(begin>=uintptr_t(base) && end-uintptr_t(base)<=bytes,"matrix exceeds allocation");
        return;
    }
};

inline void validate(span out, std::initializer_list<span> inputs, hipStream_t stream) {
    for (auto x : inputs)
        require(x.end<=out.begin || out.end<=x.begin,"output must not overlap inputs or scales");
    int device;
    HK_CHECK(hipGetDevice(&device));
    if (stream) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(stream,&owner));
        require(owner==device,"stream device mismatch");
    }
    // The device ordinal is stable for the process. No storage or stream
    // attributes are cached. Concurrent first use may repeat the query.
    static std::atomic<int> checked[16]{};
    const bool cacheable=unsigned(device)<16;
    if (!cacheable || !checked[device].load(std::memory_order_relaxed)) {
        hipDeviceProp_t prop{};
        HK_CHECK(hipGetDeviceProperties(&prop,device));
        const std::string_view name=prop.gcnArchName;
        require(name.substr(0,name.find(':'))==arch::target && prop.warpSize==64,
                "expected matching HCU architecture and wave64");
        if (cacheable) checked[device].store(1,std::memory_order_relaxed);
    }
    out.check_device(device);
    for (auto x : inputs) x.check_device(device);
    return;
}
} // namespace detail


} // namespace hk_int8
