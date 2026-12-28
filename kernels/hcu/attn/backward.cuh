// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "bwd_core.cuh"
#include "../ops_bwd/workspace.cuh"
#include <optional>
#include <limits>

namespace hk_ops::backward {
namespace fa {
using impl::require;

// Reject bool and narrowing before an index can change mask semantics.
template<class I> struct index_arg {
    I value;
    template<class U> requires (std::is_integral_v<U> && !std::is_same_v<U,bool>)
    index_arg(U x) : value(0) {
        if constexpr (std::is_signed_v<U>)
            require(int64_t(x)>=std::numeric_limits<I>::min() &&
                    int64_t(x)<=std::numeric_limits<I>::max(),"attention index out of range");
        else require(uint64_t(x)<=uint64_t(std::numeric_limits<I>::max()),"attention index out of range");
        value=static_cast<I>(x);
    }
    operator I() const { return value; }
};

template<class T,int D>
inline void launch(Args<T> p, hipStream_t st) {
    // Limit the four-panel KV sweep to 16 KiB of tile storage at D<=128.
    constexpr int block=D==32?64:D==64?32:16;
    constexpr int width=D==256?128:D;
    int qtiles=(p.n+64/p.fold-1)/(64/p.fold);
    int ktiles=std::max(1,(p.m+63)/64);
    size_t nq=size_t(p.batch)*(p.h/p.fold);
    size_t nk=size_t(p.batch)*p.hk;
    require(nq<=size_t(INT_MAX)/qtiles && nk<=size_t(INT_MAX)/ktiles/p.parts/(D/width),
            "attention backward grid too large");
    size_t tiles=(size_t(p.m)*p.hk*D+2047)/2048;
    require(p.parts==1 || tiles<=size_t(INT_MAX)/p.batch,"attention join grid too large");
    if (p.delta) prepare<T,D><<<(size_t(p.tq)*p.h+15)/16,256,0,st>>>(p);
    sweep<T,D,false,block><<<nq*qtiles,256,0,st>>>(p);
    sweep<T,D,true,block,width><<<nk*ktiles*p.parts*(D/width),256,0,st>>>(p);
    if (p.parts>1) join<T><<<tiles*p.batch,256,0,st>>>(p,unsigned(tiles));
    HK_CHECK(hipGetLastError());
    return;
}

template<class T>
inline void submit(Args<T> p, int device, hipStream_t st) {
    int group=p.h/p.hk;
    p.fold=group%4==0?4:group%2==0?2:1;
    hipStreamCaptureStatus status;
    HK_CHECK(hipStreamIsCapturing(st,&status));
    auto enqueue=[&]() {
        switch (p.d) {
            case 32: launch<T,32>(p,st); break;
            case 64: launch<T,64>(p,st); break;
            case 128: launch<T,128>(p,st); break;
            case 256: launch<T,256>(p,st); break;
        }
        return;
    };
    if (status!=hipStreamCaptureStatusNone) return enqueue();
    // Keep the second region float4 aligned. Never allocate partials
    // above one slot. A large standalone delta uses stream-ordered memory.
    size_t n=(size_t(p.tq)*p.h+3)&~size_t(3);
    size_t stride=2*size_t(p.tk)*p.hk*p.d;
    int block=p.d==32?64:p.d==64?32:16;
    int cu=hk_ops::detail::checked_cu(device);
    int64_t groups=int64_t(p.batch)*p.hk;
    for (int s=2; s<=64 && p.tk && p.m; s*=2) {
        if (groups>8LL*cu/s/((p.m+63)/64)/(p.d==256?2:1) ||
            s>int64_t((p.n+block-1)/block)*group ||
            n+s*stride>pool::slot_bytes/sizeof(float)) break;
        p.parts=s;
    }
    pool::PoolLease tmp(st,(n+(p.parts>1?p.parts*stride:0))*sizeof(float));
    p.delta=tmp.data();
    if (p.parts>1) p.tmp=p.delta+n;
    enqueue();
    tmp.release();
    return;
}

template<class T>
inline int validate(tensor<T> dy,tensor<T> q,tensor<T> k,tensor<T> v,tensor<T> out,
                    tensor<float> lse,tensor<T> dq,tensor<T> dk,tensor<T> dv,
                    float scale,hipStream_t st) {
    require(q.matches(dy) && q.matches(out) && q.matches(dq) && k.matches(v) &&
            k.matches(dk) && k.matches(dv),"attention backward shape mismatch");
    int d=q.cols();
    require(d==32 || d==64 || d==128 || d==256,"unsupported head dimension");
    require(std::isfinite(scale),"expected finite attention scale");
    int dev;
    HK_CHECK(hipGetDevice(&dev));
    hk_ops::detail::validate<T>(st,{dy,q,k,v,out},{dq,dk,dv},lse,dev);
    return dev;
}
} // namespace fa

// Use the output and natural-log LSE saved by the matching forward.
template<impl::activation T>
inline void attention(tensor<T> dout,tensor<T> q,tensor<T> k,tensor<T> v,
                      tensor<T> out,tensor<float> lse,tensor<T> dq,tensor<T> dk,tensor<T> dv,
                      bool causal=false,fa::index_arg<int64_t> causal_offset=0,hk_ops::attention::window win={},
                      std::optional<float> scale=std::nullopt,hipStream_t stream=nullptr) {
    using impl::require;
    namespace fw=hk_ops::attention::detail;
    require(q.rank()==4 && k.rank()==4,"expected Q/K [B,N,H,D]");
    int b=q.dim(0),n=q.dim(1),m=k.dim(1),h=q.dim(2),hk=k.dim(2),d=q.cols();
    require(k.dim(0)==b && k.cols()==d && h%hk==0 && n<=(1<<28) && m<=(1<<28),
            "incompatible batch, sequence or head dimensions");
    require((lse.rank()==3 || (lse.rank()==4 && lse.dim(2)==1)) &&
            lse.dim(0)==b && lse.dim(1)==h && lse.cols()==n,"expected LSE [B,H,Nq] or [B,H,1,Nq]");
    require(causal || win.left>=0 || win.right>=0 || !causal_offset,"unexpected causal offset");
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    int dev=fa::validate(dout,q,k,v,out,lse,dq,dk,dv,factor,stream);
    int lo=win.left<0 ? -fw::diagonal_limit : fw::diagonal(causal_offset,-int64_t(win.left));
    int hi=causal ? fw::diagonal(causal_offset,0) :
           win.right<0 ? fw::diagonal_limit : fw::diagonal(causal_offset,win.right);
    fa::submit(fa::Args<T>{dout.data(),q.data(),k.data(),v.data(),out.data(),lse.data(),
               dq.data(),dk.data(),dv.data(),nullptr,nullptr,b,h,hk,d,n,m,b*n,b*m,lo,hi,factor},dev,stream);
    return;
}

template<class T> using packed_kv=std::type_identity_t<hk_ops::attention::kv_view<T>>;

template<impl::activation T>
inline void attention_varlen(tensor<T> dout,tensor<T> q,packed_kv<T> k,packed_kv<T> v,
        tensor<T> out,tensor<float> lse,tensor<T> dq,packed_kv<T> dk,packed_kv<T> dv,
        hk_ops::attention::prefix_view cq,hk_ops::attention::prefix_view ck,
        fa::index_arg<int> max_q,fa::index_arg<int> max_k,
        bool causal=false,hk_ops::attention::window win={},std::optional<float> scale=std::nullopt,
        hipStream_t stream=nullptr) {
    using impl::require;
    namespace fw=hk_ops::attention::detail;
    require(q.rank()==3,"expected Q [Tq,H,D]");
    int tq=q.dim(0),tk=k.tokens(),h=q.dim(1),hk=k.heads(),d=q.cols();
    require(h%hk==0 && tq<=(1<<28) && tk<=(1<<28) && max_q>0 && max_q<=(1<<28) &&
            max_k>=0 && max_k<=(1<<28),"invalid sequence bound or GQA ratio");
    require(lse.rank()==2 && lse.dim(0)==h && lse.cols()==tq,"expected LSE [H,Tq]");
    require(cq.size==ck.size && cq.size>=2 && cq.size<=(1<<27)+1,"invalid prefix size");
    for (auto x : {k,v,dk,dv})
        require(x.width()==d && x.heads()==hk && x.tokens()==tk,"incompatible packed KV shape");
    auto view=[&](packed_kv<T> x) { return tk ? x.nonempty() : tensor<T>{}; };
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    int dev=fa::validate(dout,q,view(k),view(v),out,lse,dq,view(dk),view(dv),factor,stream);
    if (!tk)
        for (auto x : {k,v,dk,dv})
            if (x.data()) fw::check_extra(x.data(),0,dev,dq,lse);
    for (auto x : {cq,ck}) {
        require(uintptr_t(x.data)%alignof(int32_t)==0,"misaligned prefix");
        for (auto dst : {dq,view(dk),view(dv)})
            fw::check_extra(x.data,x.size*sizeof(int32_t),dev,dst,lse);
    }
    fa::submit(fa::Args<T>{dout.data(),q.data(),k.data(),v.data(),out.data(),lse.data(),
               dq.data(),dk.data(),dv.data(),cq.data,ck.data,int(cq.size)-1,h,hk,d,max_q,max_k,
               tq,tk,fw::radius(win.left),causal?0:fw::radius(win.right),factor},dev,stream);
    return;
}
} // namespace hk_ops::backward
