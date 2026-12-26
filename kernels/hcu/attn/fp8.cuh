// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "OCP FP8 attention requires KITTENS_GFX938"
#else
#include "kernel.cuh"
#include "fp8_prefill.cuh"
#include "fp8_stream.cuh"

namespace hk_ops::attention {
struct descale_view {
    const float* data=nullptr;
    int64_t size=0;
};

struct fp8_scales {
    descale_view q, k, v, out{};
};

// A contiguous view. Only the first dimension of a packed or paged KV
// view may be zero. Preserve the storage dtype through host validation.
class fp8_view {
    void* ptr_;
    int rank_, kind_;
    std::array<int,4> shape_{};
    size_t rows_=1;
public:
    template<class T> requires (kittens::fp8_value<T> || std::is_same_v<T,kittens::bf16> ||
                               std::is_same_v<T,kittens::half>)
    fp8_view(T* p,std::span<const int64_t> shape) : ptr_(p),rank_(int(shape.size())) {
        using hk_ops::detail::require;
        kind_=std::is_same_v<T,kittens::fp8e4m3> ? 0 : std::is_same_v<T,kittens::bf8> ? 1 :
              std::is_same_v<T,kittens::bf16> ? 2 : 3;
        require(shape.size()==3 || shape.size()==4,"expected rank 3 or 4 attention view");
        require(uintptr_t(p)%alignof(T)==0,"misaligned attention view");
        for (int j=0;j<rank_;j++) {
            require(shape[j]>=(j!=0) && shape[j]<=INT_MAX,"invalid attention dimension");
            shape_[j]=int(shape[j]);
            if (j+1<rank_) {
                rows_*=shape_[j];
                require(rows_<=INT_MAX,"attention view too large");
            }
        }
        require((p || !rows_) && uintptr_t(p)<=UINTPTR_MAX-bytes(),"invalid attention span");
    }
    template<class T> requires (kittens::fp8_value<T> || std::is_same_v<T,kittens::bf16> ||
                               std::is_same_v<T,kittens::half>)
    fp8_view(T* p,std::initializer_list<int64_t> shape)
        : fp8_view(p,std::span<const int64_t>(shape)) {}
    void* data() const { return ptr_; }
    int kind() const { return kind_; }
    int rank() const { return rank_; }
    int dim(int i) const { return shape_.at(i); }
    int heads() const { return dim(rank_-2); }
    int width() const { return dim(rank_-1); }
    int tokens() const { return int(rows_/heads()); }
    size_t bytes() const { return rows_*width()*(kind_<2 ? 1 : 2); }
    bool matches(fp8_view x) const { return rank_==x.rank_ && shape_==x.shape_; }
};

namespace ocp {
template<int D>
inline void issue(Params p, int extent, int device, hipStream_t stream) {
    using hk_ops::detail::require;
    const int g=p.h/p.hk;
    int fold=g%4==0 ? 4 : g%2==0 ? 2 : 1;
    bool mixed=p.fq || p.fk || p.fv;
    bool matrix=!p.page || (p.fq<2 && p.page%16==0 && (p.nq>1 || g%4==0));
    if (mixed || p.nq>64) fold=1;
    const int tiles=1+(p.nq-1)/(64/fold);
    bool aligned=!((uintptr_t(p.k)|uintptr_t(p.v))&7);
    int64_t slots=int64_t(p.nq)*g;
    require(matrix || slots<=INT_MAX-4,"too many query slots");
    int m=!aligned ? 2 : slots==1 ? 1 : slots<=2 || (D==128 && g<=4) ? 2 : 4;
    int per=matrix ? tiles : int((slots+m-1)/m);
    int heads=matrix ? p.h/fold : p.hk;
    require(heads<=65535 && int64_t(per)*p.batch<=INT_MAX,"attention grid too large");
    int64_t blocks=int64_t(per)*p.batch*heads;
    p.splits=1;
    if (!p.cq && extent>=512 && p.nq<=64) {
        int cu=hk_ops::detail::checked_cu(device);
        int limit=std::min({32,extent/256,int((2*cu+blocks-1)/blocks)});
        if (limit>=2) {
            hipStreamCaptureStatus state;
            HK_CHECK(hipStreamIsCapturing(stream,&state));
            if (state==hipStreamCaptureStatusNone) {
                while (2*p.splits<=limit) p.splits*=2;
                constexpr size_t cap=hk_gemm::detail::max_partials*hk_gemm::detail::partial_bytes;
                while (p.splits>1 && size_t(p.tq)*p.h*p.splits*(D+1)*sizeof(float)>cap)
                    p.splits/=2;
            }
        }
    }
    dim3 grid(per*p.batch,heads,p.splits);
    auto run=[&]() {
        if (matrix) {
            auto start=[&]<bool P>() {
                if (mixed) prefill<D,1,P,true><<<grid,256,0,stream>>>(p,tiles);
                else if (fold==4) prefill<D,4,P,false><<<grid,256,0,stream>>>(p,tiles);
                else if (fold==2) prefill<D,2,P,false><<<grid,256,0,stream>>>(p,tiles);
                else prefill<D,1,P,false><<<grid,256,0,stream>>>(p,tiles);
                return;
            };
            if (p.page) start.template operator()<true>();
            else start.template operator()<false>();
        } else {
            auto start=[&]<class K,class V>() {
                if (!aligned) streaming<D,2,1,K,V><<<grid,256,0,stream>>>(p,per);
                else if (m==1) streaming<D,1,8,K,V><<<grid,256,0,stream>>>(p,per);
                else if (m==2) streaming<D,2,8,K,V><<<grid,256,0,stream>>>(p,per);
                else streaming<D,4,4,K,V><<<grid,256,0,stream>>>(p,per);
                return;
            };
            if (p.fk) {
                if (p.fv) start.template operator()<E,E>();
                else start.template operator()<E,A>();
            } else if (p.fv) start.template operator()<A,E>();
            else start.template operator()<A,A>();
        }
        HK_CHECK(hipGetLastError());
        return;
    };
    if (p.splits==1) run();
    else {
        constexpr size_t unit=hk_gemm::detail::partial_bytes;
        size_t bytes=size_t(p.tq)*p.h*p.splits*(D+1)*sizeof(float);
        hk_gemm::detail::PoolLease<detail::split_pool> lease(stream,int((bytes+unit-1)/unit));
        p.part=reinterpret_cast<float*>(lease.data());
        run();
        join_parts<D><<<p.h*p.tq,D,0,stream>>>(p);
        HK_CHECK(hipGetLastError());
        lease.release();
    }
    return;
}
inline void submit(fp8_view q,fp8_view k,fp8_view v,fp8_view out,fp8_scales scales,
                   bool packed,bool paged,prefix_view cq,prefix_view ck,table_view table,
                   int mq,int mk,bool causal,int64_t offset,window win,std::optional<float> scale,
                   tensor<float> lse,hipStream_t stream) {
    using hk_ops::detail::require;
    require(q.rank()==(packed ? 3 : 4) && q.tokens()>0 && q.matches(out),"invalid Q/O shape");
    require((paged || q.kind()<2) && k.kind()<2 && v.kind()<2 && out.kind()!=1,"invalid OCP dtype");
    require(k.matches(v) && (paged || k.rank()==q.rank()),"invalid KV layout");
    int d=q.width(), h=q.heads(), hk=k.heads(), tq=q.tokens();
    require((d==64 || d==128 || d==256) && k.width()==d && h%hk==0,"invalid attention dimensions");
    require(int64_t(hk)*32*d<=UINT32_MAX,"KV stride too large");
    require(tq<=(1<<28) && mq>0 && mq<=(1<<28) && mk>=0 && mk<=(1<<28),"invalid sequence bounds");
    if (packed) require(cq.size>=2 && cq.size<=(1<<27)+1,"invalid prefix length");
    int batch=packed ? int(cq.size-1) : q.dim(0);
    int page=paged ? (k.rank()==3 ? 1 : k.dim(1)) : 0;
    if (paged) {
        require(ck.size==batch && table.batch==batch && table.cols>=0 && table.cols<=INT_MAX &&
                table.pitch>=table.cols && table.pitch<=INT_MAX,"invalid cache metadata");
        require(!mk || (k.dim(0)>0 && table.cols>=(mk-1)/page+1),"insufficient page table");
    } else if (packed) require(ck.size==cq.size,"inconsistent prefix lengths");
    else require(k.dim(0)==batch,"inconsistent batch");
    if (lse) {
        if (packed) require(lse.rank()==2 && lse.dim(0)==h && lse.cols()==tq,"expected LSE [H,Tq]");
        else require(lse.rank()==3 && lse.dim(0)==batch && lse.dim(1)==h && lse.cols()==mq,
                     "expected LSE [B,H,Nq]");
    }
    int device;
    HK_CHECK(hipGetDevice(&device));
    hk_ops::detail::validate<kittens::bf16>(stream,{},{},lse,device);
    auto check=[&](const void* ptr,size_t size,bool output=false) {
        if (!ptr && !size) return;
        detail::check_extra(ptr,size,device,tensor<float>{},lse);
        auto dst=uintptr_t(out.data()), src=uintptr_t(ptr);
        require(output || !size || src+size<=dst || dst+out.bytes()<=src,"overlap with output");
        return;
    };
    check(out.data(),out.bytes(),true);
    for (auto x : {q,k,v}) check(x.data(),x.bytes());
    auto meta=[&](const int* data,size_t size) {
        require(uintptr_t(data)%4==0,"misaligned metadata");
        check(data,size*4);
        return;
    };
    if (packed) meta(cq.data,batch+1);
    if (packed || paged) meta(ck.data,ck.size);
    if (paged && table.cols) meta(table.data,size_t(batch-1)*table.pitch+table.cols);
    auto stride=[&](descale_view s,int n,bool needed=true) {
        if (!needed) {
            require(!s.data && !s.size,"unexpected scale");
            return 0;
        }
        require((s.size==1 || s.size==n) && uintptr_t(s.data)%4==0,"invalid descale vector");
        check(s.data,size_t(s.size)*4);
        return int(s.size>1);
    };
    Params p{};
    p.q=static_cast<const byte*>(q.data());
    p.k=static_cast<const byte*>(k.data());
    p.v=static_cast<const byte*>(v.data());
    p.out=out.data();
    p.lse=lse.data();
    p.sq=scales.q.data;
    p.sk=scales.k.data;
    p.sv=scales.v.data;
    p.so=scales.out.data;
    p.iq=stride(scales.q,h,q.kind()<2);
    p.ik=stride(scales.k,hk);
    p.iv=stride(scales.v,hk);
    p.io=stride(scales.out,h,out.kind()==0);
    p.cq=cq.data;
    p.ck=paged ? nullptr : ck.data;
    p.table=table.data;
    p.length=paged ? ck.data : nullptr;
    p.batch=batch;
    p.h=h;
    p.hk=hk;
    p.nq=mq;
    p.nk=mk;
    p.tq=tq;
    p.tk=k.tokens();
    p.page=page;
    p.pages=k.dim(0);
    p.pitch=int(table.pitch);
    p.cols=int(table.cols);
    p.reciprocal=page>1 ? unsigned((1ull<<32)/page) : UINT32_MAX;
    p.fq=q.kind();
    p.fk=k.kind();
    p.fv=v.kind();
    p.fo=out.kind()==0 ? 2 : out.kind()-2;
    p.scale=scale.value_or(1.f/std::sqrt(float(d)));
    require(std::isfinite(p.scale),"nonfinite attention scale");
    int left=win.left, right=causal ? 0 : win.right;
    p.lo=left<0 ? -detail::diagonal_limit : detail::diagonal(offset,-int64_t(left));
    p.hi=right<0 ? detail::diagonal_limit : detail::diagonal(offset,right);
    int extent=left>=0 && right>=0 ? int(std::min<int64_t>(mk,int64_t(left)+right+mq)) : mk;
    if (d==64) issue<64>(p,extent,device,stream);
    else if (d==128) issue<128>(p,extent,device,stream);
    else issue<256>(p,extent,device,stream);
    return;
}
} // namespace ocp

inline void launch_fp8(fp8_view q, fp8_view k, fp8_view v, fp8_view out,
                      fp8_scales scales, bool causal=false, int64_t causal_offset=0,
                      window win={}, std::optional<float> scale=std::nullopt,
                      tensor<float> lse={}, hipStream_t stream=nullptr) {
    ocp::submit(q,k,v,out,scales,false,false,{},{},{},q.dim(1),k.dim(1),
                causal,causal_offset,win,scale,lse,stream);
    return;
}

inline void launch_varlen_fp8(fp8_view q, fp8_view k, fp8_view v, fp8_view out,
                      prefix_view cu_q, prefix_view cu_k,
                      int max_q, int max_k, fp8_scales scales, bool causal=false,
                      window win={}, std::optional<float> scale=std::nullopt,
                      tensor<float> lse={}, hipStream_t stream=nullptr) {
    ocp::submit(q,k,v,out,scales,true,false,cu_q,cu_k,{},max_q,max_k,
                causal,0,win,scale,lse,stream);
    return;
}

inline void launch_paged_fp8(fp8_view q, fp8_view k, fp8_view v, fp8_view out,
                      table_view table, lengths_view lengths,
                      int max_k, fp8_scales scales, bool causal=false,
                      window win={}, std::optional<float> scale=std::nullopt,
                      tensor<float> lse={}, hipStream_t stream=nullptr) {
    ocp::submit(q,k,v,out,scales,false,true,{},lengths,table,q.dim(1),max_k,
                causal,0,win,scale,lse,stream);
    return;
}

inline void launch_paged_varlen_fp8(fp8_view q, fp8_view k, fp8_view v, fp8_view out,
                      prefix_view cu_q, table_view table, lengths_view lengths,
                      int max_q, int max_k, fp8_scales scales, bool causal=false,
                      window win={}, std::optional<float> scale=std::nullopt,
                      tensor<float> lse={}, hipStream_t stream=nullptr) {
    ocp::submit(q,k,v,out,scales,true,true,cu_q,lengths,table,max_q,max_k,
                causal,0,win,scale,lse,stream);
    return;
}
} // namespace hk_ops::attention
#endif
