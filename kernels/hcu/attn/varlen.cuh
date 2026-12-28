// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops/tensor.cuh"
#include <algorithm>

namespace hk_ops::attention {
struct window { int left=-1, right=-1; };

struct prefix_view {
    const int32_t* data;
    int64_t size;
};

// Only the packed KV token dimension may be zero. Ordinary tensors keep
// their positive-dimension contract, including Q and output tensors.
template<class T>
class kv_view {
    T* ptr_;
    int tokens_, heads_, width_;
public:
    kv_view(tensor<T> x) : ptr_(x.data()), tokens_(x.dim(0)), heads_(x.dim(1)), width_(x.cols()) {
        hk_ops::detail::require(x.rank()==3,"expected KV [tokens,heads,D]");
    }
    kv_view(T* ptr, int64_t tokens, int64_t heads, int64_t width)
        : ptr_(ptr), tokens_(0), heads_(0), width_(0) {
        hk_ops::detail::require(tokens>=0 && tokens<=INT_MAX && heads>0 && heads<=INT_MAX &&
            width>0 && width<=INT_MAX && uintptr_t(ptr)%alignof(T)==0,"invalid KV view");
        if (tokens) (void)tensor<T>{ptr,{tokens,heads,width}};
        tokens_=int(tokens);
        heads_=int(heads);
        width_=int(width);
    }
    T* data() const { return ptr_; }
    int tokens() const { return tokens_; }
    int heads() const { return heads_; }
    int width() const { return width_; }
    tensor<T> nonempty() const {
        return tensor<T>{ptr_,{tokens_,heads_,width_}};
    }
};

namespace detail {
constexpr int diagonal_limit=1<<29;

// Clamp the result, not the center. Guard the addition itself at INT64_MIN/MAX.
inline int diagonal(int64_t center, int64_t delta) {
    if (center < -diagonal_limit-delta) return -diagonal_limit;
    if (center >  diagonal_limit-delta) return  diagonal_limit;
    return int(center+delta);
}

inline int radius(int x) {
    return x<0 ? diagonal_limit : std::min(x,diagonal_limit);
}

template<class T>
inline void check_extra(const void* data, size_t bytes, int device, tensor<T> out, tensor<float> lse) {
    using hk_ops::detail::require;
    auto start=uintptr_t(data);
    require(start && start<=UINTPTR_MAX-bytes,"invalid device span");
    hipPointerAttribute_t attr{};
    HK_CHECK(hipPointerGetAttributes(&attr,data));
    require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected same GPU storage");
    hipDeviceptr_t base{};
    size_t capacity;
    HK_CHECK(hipMemGetAddressRange(&base,&capacity,const_cast<void*>(data)));
    require(bytes<=capacity && start-uintptr_t(base)<=capacity-bytes,"view exceeds allocation");
    auto separate=[&](auto dst) {
        require(!dst || !bytes || dst.address()+dst.bytes()<=start || start+bytes<=dst.address(),
                "prefix must not overlap output");
    };
    separate(out);
    separate(lse);
    return;
}

template<class T>
struct WindowArgs {
    const T *q, *k, *v;
    T* o;
    float* lse;
    int nq, nk, h, hk;
    bool causal, descending;
    float scale;
    const int32_t *cq, *ck;
    int batch, ld, tk;
    // Packed launches pass radii here. The CTA converts them to signed
    // diagonal bounds after validating its own sequence.
    int diag_lo, diag_hi;
    bool compact=false;
};

// P(b)=floor(cu_q[b]/span)+b. Each difference covers ceil(length/span).
// A partial last tile or a spare tile never changes another sequence's base.
template<int D, class T>
__device__ inline bool slice(WindowArgs<T>& p, int span, int nh, int& b, int& head, int& start) {
    int nb=(p.nq+span-1)/span;
    int idx=blockIdx.x, tile;
    if (!p.cq) {
        b=idx/(nb*nh);
        int u=idx%(nb*nh);
        head=u/nb;
        tile=u%nb;
    } else {
        auto scalar=[](int x) { return __builtin_amdgcn_readfirstlane(x); };
        head=idx%nh;
        int pos=idx/nh;
        b=pos/nb;
        if (p.compact) {
            int hi=p.batch;
            b=0;
            while (hi-b>1) {
                int mid=b+(hi-b)/2;
                int x=scalar(p.cq[mid]);
                if (unsigned(x)>unsigned(p.ld)) return false;
                if (x/span+mid<=pos) b=mid;
                else hi=mid;
            }
        }
        int q=scalar(p.cq[b]), qe=scalar(p.cq[b+1]);
        int k=scalar(p.ck[b]), ke=scalar(p.ck[b+1]);
        if (b==0 && (q!=0 || k!=0)) return false;
        if (q<0 || qe<=q || qe>p.ld || k<0 || ke<k || ke>p.tk ||
            qe-q>p.nq || ke-k>p.nk) return false;
        tile=p.compact ? pos-q/span-b : pos%nb;
        p.nq=qe-q;
        p.nk=ke-k;
        nb=(p.nq+span-1)/span;
        if (unsigned(tile)>=unsigned(nb)) return false;
        int shift=p.nk-p.nq;
        p.diag_lo=shift-p.diag_lo;
        p.diag_hi=shift+p.diag_hi;
        p.q+=size_t(q)*p.h*D;
        p.o+=size_t(q)*p.h*D;
        if (k) {
            p.k+=size_t(k)*p.hk*D;
            p.v+=size_t(k)*p.hk*D;
        }
        if (p.lse) p.lse+=q;
        b=0;
    }
    start=__builtin_amdgcn_readfirstlane((p.descending?nb-1-tile:tile)*span);
    head=__builtin_amdgcn_readfirstlane(head);
    return true;
}

template<class T>
inline int grid(WindowArgs<T>& p, int span, int heads) {
    int64_t rect=int64_t(p.batch)*((p.nq+span-1)/span);
    int64_t tight=int64_t(p.ld/span)+p.batch;
    p.compact=p.cq && tight<rect;
    int64_t tiles=p.compact?tight:rect;
    hk_ops::detail::require(tiles<=INT_MAX/heads,"attention grid too large");
    return int(tiles)*heads;
}
} // namespace detail
} // namespace hk_ops::attention
