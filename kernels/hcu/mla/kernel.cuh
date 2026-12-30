// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "work.cuh"
#include "workspace.cuh"
#include <optional>

namespace hk_mla {
namespace detail {
inline size_t slice_bytes(const args& p) {
    return size_t(p.active_tq)*p.h*513*sizeof(float);
}

inline int bounded_splits(const args& p,int desired) {
    return std::max(1,std::min(desired,int(slot_bytes/slice_bytes(p))));
}

inline int blocks(const args& p,int m) {
    int64_t n=p.cq && !(p.page && p.nq==1) ? int64_t(p.active_tq)*p.h/m+p.b : int64_t(p.b)*(1+(p.nq*p.h-1)/m);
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
    auto workspace=opt.workspace.get();
    if (!workspace.rank) HK_CHECK(hipStreamIsCapturing(opt.stream,&status));
    int hint=idx.kind==topology::paged_csr && idx.max_k<0
             ? int(std::min<int64_t>(INT_MAX,int64_t(p.tk)*p.page/p.b)) : p.nk;
    bool aligned=(uintptr_t(p.q)|uintptr_t(p.kv)|uintptr_t(p.o))%8==0;
    int m=(!aligned || p.nk<=8 || (p.h<8 && p.nq==1)) ? 4 : p.h>=32 ? 32 : 16;
    bool tile=fo<2 && m!=4 && (uintptr_t(p.q)|uintptr_t(p.kv))%16==0 &&
              (p.page ? p.pages<=INT_MAX/p.page : p.ck || int64_t(p.b)*p.nk<=INT_MAX);
    bool single=tile && p.page && p.nq==1 && opt.window_left<0;
    bool fast=single && p.shift>=0 && fq==fk && fk==fo && uintptr_t(p.o)%16==0;
    int n=blocks(p,m);
    // One tile can span several query positions. Bound the union of
    // their windows before deciding whether an ordered join is worthwhile.
    int positions=2+(m-2)/p.h;
    int span=int(std::min<int64_t>(hint,p.hi-p.lo+positions));
    if (m==32 && ((single && int64_t(n)*std::clamp(hint/64,1,64)<cu) ||
                  (tile && span<hint && span<256 && n<=cu/2))) {
        m=16;
        n=blocks(p,m);
    }
    if (status==hipStreamCaptureStatusNone && n<2*cu) {
        if (single) {
            // Whole rounds of blocks avoid an almost empty final per_round.
            // The scan shrinks as 1/s, while the ordered join grows as s.
            // A long scan amortizes a second round and its extra partials.
            int per_round=cu/n;
            int target=(m==16 ? 2 : 1)*per_round;
            if (m==32 && hint>=1024 && hint/256>=per_round) target=(2*cu)/n;
            int balance=int(std::sqrt(double(hint)/4.0));
            p.splits=std::max(1,std::min({64,target,hint/64,balance}));
        } else {
            int target=1+(2*cu-1)/n;
            p.splits=std::max(1,std::min({64,target,span/(m==4 ? 32 : 128)}));
        }
    }
    if (status==hipStreamCaptureStatusNone && opt.num_kv_splits)
        p.splits=std::min(64,opt.num_kv_splits);
    std::optional<split_lease> mem;
    if (workspace.rank) {
        p.splits=std::max(1,std::min(p.splits,int(workspace.bytes/slice_bytes(p))));
        p.part=static_cast<float*>(workspace.ptr);
    } else p.splits=bounded_splits(p,p.splits);
    if (p.splits>1 && !workspace.rank) {
        mem.emplace(opt.stream,slice_bytes(p)*p.splits);
        p.part=mem->data();
    }
    dim3 grid(n,p.splits);
    if (fast) {
        if (fq==0) {
            if (m==16) decode::forward<bf16,1><<<grid,256,0,opt.stream>>>(p);
            else decode::forward<bf16,2><<<grid,256,0,opt.stream>>>(p);
        } else {
            if (m==16) decode::forward<half,1><<<grid,256,0,opt.stream>>>(p);
            else decode::forward<half,2><<<grid,256,0,opt.stream>>>(p);
        }
    } else if (tile) {
        auto tiled=[&]<class T,bool FP8=false>() {
            if (m==16) decode::forward<T,1,true,FP8><<<grid,256,0,opt.stream>>>(p);
            else decode::forward<T,2,true,FP8><<<grid,256,0,opt.stream>>>(p);
        };
#ifdef KITTENS_GFX938
        if (fk>=2) {
            if (!fq) tiled.template operator()<bf16,true>();
            else tiled.template operator()<half,true>();
        } else
#endif
        if (!fq) tiled.template operator()<bf16>();
        else tiled.template operator()<half>();
    } else if (m==4) stream_forward<4><<<grid,64,0,opt.stream>>>(p);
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
        if (p.cq && p.page && p.nq==1 && p.b<=65535) {
            dim3 jobs(p.h,p.b);
            if (p.active_tq*p.h<=cu) join_single<1><<<jobs,512,0,opt.stream>>>(p);
            else join_single<4><<<jobs,128,0,opt.stream>>>(p);
        } else join_parts<512><<<p.h*p.active_tq,512,0,opt.stream>>>(p);
        HK_CHECK(hipGetLastError());
    }
    if (mem) mem->release();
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

template<detail::narrow T>
inline void launch_paged_csr(view<T> q,view<T> kv,view<T> out,view<int> qo_indptr,
                             view<int> kv_indptr,view<int> kv_page_indices,view<int> kv_last_page_lens,
                             int max_seqlen_q,int max_seqlen_k=-1,options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute(q.get(),kv.get(),out.get(),f,f,f,
        {detail::topology::paged_csr,qo_indptr,kv_indptr,kv_page_indices,kv_last_page_lens,
         max_seqlen_q,max_seqlen_k},opt);
    return;
}
} // namespace hk_mla
