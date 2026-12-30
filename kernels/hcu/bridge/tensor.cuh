// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <array>
#include <climits>
#include <concepts>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace hk_bridge {
// External enum ordinals are deliberately not part of the interface.
enum class dtype { f16, bf16, f32, i32, i64, i8, e4m3fn, e5m2 };

template<class X>
concept tensor_like = requires(const X& x,int i) {
    { x.data_ptr() } -> std::convertible_to<void*>;
    { x.dim() } -> std::integral;
    { x.numel() } -> std::integral;
    { x.size(i) } -> std::integral;
    { x.stride(i) } -> std::integral;
    { x.is_contiguous() } -> std::convertible_to<bool>;
    { x.device_id } -> std::convertible_to<int>;
    x.dtype();
};

namespace detail {
inline void require(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
    return;
}
template<class T> consteval dtype tag() {
    if constexpr (std::same_as<T,kittens::half>) return dtype::f16;
    else if constexpr (std::same_as<T,kittens::bf16>) return dtype::bf16;
    else if constexpr (std::same_as<T,float>) return dtype::f32;
    else if constexpr (std::same_as<T,int>) return dtype::i32;
    else if constexpr (std::same_as<T,int64_t>) return dtype::i64;
    else if constexpr (std::same_as<T,kittens::int8>) return dtype::i8;
#ifdef KITTENS_GFX938
    else if constexpr (std::same_as<T,kittens::fp8e4m3>) return dtype::e4m3fn;
    else if constexpr (std::same_as<T,kittens::fp8e5m2>) return dtype::e5m2;
#endif
    else static_assert(!sizeof(T),"unsupported bridge dtype");
}
} // namespace detail

// A non-owning snapshot. Rank zero denotes an absent optional argument.
class tensor {
    void* ptr_=nullptr;
    int device_=-1,rank_=0;
    dtype type_{};
    std::array<int64_t,4> dims_{};
    int64_t pitch_=0;
    bool dense_=true;
public:
    tensor()=default;
    template<tensor_like X,class Map>
    explicit tensor(const X& x,Map map) {
        using detail::require;
        require(x.dim()>0 && x.dim()<=4 && x.device_id>=0,"invalid tensor rank or device");
        rank_=int(x.dim());
        device_=x.device_id;
        type_=map(x.dtype());
#ifndef KITTENS_GFX938
        require(type_!=dtype::e4m3fn && type_!=dtype::e5m2,"FP8 requires KITTENS_GFX938");
#endif
        int64_t count=1;
        for (int j=rank_-1;j>=0;--j) {
            int64_t d=x.size(j);
            require(d>=0 && d<=INT_MAX && (!d || count<=INT64_MAX/d),"tensor extent overflow");
            dims_[j]=d;
            if (d>1 && x.stride(j)!=count) dense_=false;
            count*=d;
        }
        require(uint64_t(count)==uint64_t(x.numel()),"inconsistent element count");
        if (!count) dense_=true;
        if (dense_) require(x.is_contiguous(),"unexpected layout");
        else {
            pitch_=x.stride(0);
            require(rank_==2 && pitch_>=dims_[1] && (dims_[1]==1 || x.stride(1)==1),
                    "expected dense or row-pitched matrix");
        }
        ptr_=x.data_ptr();
        require(!count || ptr_,"null storage");
    }
    explicit operator bool() const { return rank_!=0; }
    dtype type() const {
        detail::require(rank_!=0,"missing tensor");
        return type_;
    }
    int device() const { return device_; }
    template<class T,template<class> class View,bool Pitched=false>
    View<T> as(int device) const {
        if (!rank_) return {};
        detail::require(device==device_ && type_==detail::tag<T>(),"wrong tensor device or dtype");
        std::span<const int64_t> shape{dims_.data(),size_t(rank_)};
        if constexpr (Pitched) {
            if (!dense_) return {static_cast<T*>(ptr_),shape,pitch_};
        }
        detail::require(dense_,"expected contiguous storage");
        return {static_cast<T*>(ptr_),shape};
    }
};

struct context {
    hipStream_t stream=nullptr;
    bool trusted_device_pointers=false;
};

namespace detail {
// Per-call guard. A trusted pointer still has to match the stream's device.
struct scope {
    int previous,device;
    explicit scope(context c,const tensor& anchor):device(anchor.device()) {
        require(device>=0,"missing input");
        HK_CHECK(hipGetDevice(&previous));
        if (c.stream) {
            hipDevice_t owner;
            HK_CHECK(hipStreamGetDevice(c.stream,&owner));
            require(owner==device,"stream device mismatch");
        }
        if (previous!=device) HK_CHECK(hipSetDevice(device));
    }
    scope(const scope&)=delete;
    scope& operator=(const scope&)=delete;
    ~scope() { if (previous!=device) (void)hipSetDevice(previous); }
};
} // namespace detail
} // namespace hk_bridge
