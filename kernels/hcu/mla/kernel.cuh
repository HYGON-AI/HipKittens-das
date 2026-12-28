// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "matrix.cuh"
#include <optional>
#include <utility>

namespace hk_mla {
namespace detail {
inline hk_gemm::detail::Slot split_pool[16][4];
using lease=hk_gemm::detail::PoolLease<split_pool>;

class workspace {
    std::optional<lease> slot;
    void* extra=nullptr;
    hipStream_t stream;
public:
    workspace(args& p,hipStream_t st):stream(st) {
        if (p.splits==1) return;
        size_t bytes=size_t(p.tq)*p.h*513*p.splits*sizeof(float);
        if (bytes<=hk_gemm::detail::max_partials*hk_gemm::detail::partial_bytes) {
            slot.emplace(stream,hk_gemm::detail::max_partials);
            p.part=reinterpret_cast<float*>(slot->data());
        } else {
            HK_CHECK(hipMallocAsync(&extra,bytes,stream));
            p.part=static_cast<float*>(extra);
        }
    }
    void release() {
        if (slot) slot->release();
        if (extra) HK_CHECK(hipFreeAsync(std::exchange(extra,nullptr),stream));
        return;
    }
    ~workspace() { if (extra) (void)hipFreeAsync(extra,stream); }
};

inline int blocks(const args& p,int m) {
    int64_t n=p.cq ? int64_t(p.tq)*p.h/m+p.b : int64_t(p.b)*(1+(p.nq*p.h-1)/m);
    require(n<=INT_MAX,"grid overflow");
    return int(n);
}

template<class T> inline void matrix(args p,dim3 grid,int m,hipStream_t stream) {
    if (m==32) matrix_forward<T,32,16><<<grid,256,0,stream>>>(p);
    else matrix_forward<T,16,16><<<grid,256,0,stream>>>(p);
    return;
}

inline void execute(storage q,storage k,storage o,int fq,int fk,int fo,index idx,options opt,scales sc={}) {
    int cu=0;
    args p=prepare(q,k,o,fq,fk,fo,idx,opt,sc,cu);
    hipStreamCaptureStatus status{};
    HK_CHECK(hipStreamIsCapturing(opt.stream,&status));
    bool aligned=(uintptr_t(p.q)|uintptr_t(p.kv)|uintptr_t(p.o))%8==0;
    int m=(!aligned || p.nk<=8 || (p.h<8 && p.nq==1)) ? 4 : p.h>=32 ? 32 : 16;
    int n=blocks(p,m);
    if (status==hipStreamCaptureStatusNone && n<2*cu) {
        int target=1+(2*cu-1)/n;
        p.splits=std::max(1,std::min({64,target,p.nk/(m==4 ? 32 : 128)}));
    }
    workspace mem(p,opt.stream);
    dim3 grid(n,p.splits);
    if (m==4) stream_forward<4><<<grid,64,0,opt.stream>>>(p);
#ifdef KITTENS_GFX938
    else if (fq>=2) {
        if (m==32) matrix_forward<half,32,16,4,true><<<grid,256,0,opt.stream>>>(p);
        else matrix_forward<half,16,16,4,true><<<grid,256,0,opt.stream>>>(p);
    }
#endif
    else if (fq==0) matrix<bf16>(p,grid,m,opt.stream);
    else matrix<half>(p,grid,m,opt.stream);
    HK_CHECK(hipGetLastError());
    if (p.splits>1) {
        join_parts<512><<<p.h*p.tq,512,0,opt.stream>>>(p);
        HK_CHECK(hipGetLastError());
    }
    mem.release();
    return;
}
} // namespace detail

template<detail::narrow T>
inline void launch(view<T> q,view<T> kv,view<T> out,options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute(q.get(),kv.get(),out.get(),f,f,f,
                    {},opt);
    return;
}

template<detail::narrow T>
inline void launch_varlen(view<T> q,view<T> kv,view<T> out,view<int> cq,view<int> ck,
                          int max_q,int max_k,options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute(q.get(),kv.get(),out.get(),f,f,f,
                    {detail::topology::packed,cq,ck,{},{},max_q,max_k},opt);
    return;
}

template<detail::narrow T>
inline void launch_paged(view<T> q,view<T> kv,view<T> out,view<int> table,view<int> lengths,
                         int max_k,options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute(q.get(),kv.get(),out.get(),f,f,f,
                    {detail::topology::paged,{},{},table,lengths,0,max_k},opt);
    return;
}

template<detail::narrow T>
inline void launch_paged_varlen(view<T> q,view<T> kv,view<T> out,view<int> cq,
                                view<int> table,view<int> lengths,int max_q,int max_k,options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute(q.get(),kv.get(),out.get(),f,f,f,
                    {detail::topology::paged_packed,cq,{},table,lengths,max_q,max_k},opt);
    return;
}
} // namespace hk_mla
