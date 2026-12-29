// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tile.cuh"

namespace hk_int8 {
namespace detail {
template<class D> concept floating_output = std::is_same_v<D,bf16> || std::is_same_v<D,half> ||
                                            std::is_same_v<D,float>;

template<class D>
inline int dimensions(matrix<int8> a, matrix<int8> bt, matrix<D> out) {
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    require(m>0 && n>0 && k>0 && bt.cols()==k && out.rows()==m && out.cols()==n,
            "expected A[M,K], Bt[N,K] and out[M,N]");
    const int64_t tiles=int64_t(1+(m-1)/64)*(1+(n-1)/64);
    require(tiles<=INT_MAX,"INT8 grid too large");
    return int(tiles);
}

template<bool Grouped, class D>
inline void dispatch(matrix<int8> a, matrix<int8> bt, matrix<D> out, scales sc,
                     int tiles, hipStream_t stream) {
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    auto run=[&]<int M, int N, int BK, bool Tail=false, bool Packed=false, int G=1,
                 mode Kind=mode::dynamic, bool Coop=Grouped>() {
        const int grid=tiles/((M/64)*(N/64));
        multiply<M,N,BK,Grouped,Tail,false,Packed,G,1,Kind,Coop><<<grid,M==64 ? 256 : 512,0,stream>>>(
            a,bt,out,sc,nullptr,1);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (m%64 || n%64 || k%64) return run.template operator()<64,64,64,true>();
    if (k%128==0 && ((tiles<=4 && k>=4096) || (tiles<=32 && k>=8192))) {
        hipStreamCaptureStatus cap=hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream,&cap)!=hipSuccess || cap!=hipStreamCaptureStatusNone)
            return run.template operator()<64,64,128>();
        const int splits=std::min({16,256/tiles,k/512});
        Lease lease(stream,tiles*splits);
        using Part=std::conditional_t<Grouped,float,int32>;
        multiply<64,64,128,Grouped,false,true,false,1,1,mode::dynamic,Grouped><<<tiles*splits,256,0,stream>>>(
            a,bt,matrix<Part>{},sc,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        reduce<Grouped><<<tiles,256,0,stream>>>(out,sc,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        lease.release();
        return;
    }
    if (m%128==0 && n%128==0 && tiles>=256) {
        const bool aligned=uintptr_t(out.raw_ptr)%16==0;
        if constexpr (Grouped) {
            if (aligned) {
                if (sc.kind==mode::block)
                    return run.template operator()<128,128,64,false,true,8,mode::block>();
                if (sc.kind==mode::column_a)
                    return run.template operator()<128,128,64,false,true,8,mode::column_a,false>();
                return run.template operator()<128,128,64,false,true,8,mode::vectors>();
            }
        } else {
            if (!aligned) return run.template operator()<128,128,64,false,false,8>();
            if (m%256==0 && tiles>=1024)
                return run.template operator()<256,128,64,false,true,4>();
            if (k%128==0)
                return run.template operator()<128,128,128,false,true,4>();
            return run.template operator()<128,128,64,false,true,4>();
        }
    }
    if (k%128==0) return run.template operator()<64,64,128>();
    return run.template operator()<64,64,64>();
}
} // namespace detail

// The integer-only overload has no scale or rounding step.
inline void launch(matrix<int8> a, matrix<int8> bt, matrix<int32> out, hipStream_t stream=nullptr) {
    using detail::span;
    const int tiles=detail::dimensions(a,bt,out);
    detail::validate(span(out),{span(a),span(bt)},stream);
    detail::dispatch<false>(a,bt,out,{},tiles,stream);
    return;
}

template<detail::floating_output D>
inline void launch(matrix<int8> a, matrix<int8> bt, matrix<D> out, matrix<float> sa, matrix<float> sb,
                   group_k tag, hipStream_t stream=nullptr) {
    using detail::require;
    using detail::mode;
    using detail::span;
    const int tiles=detail::dimensions(a,bt,out);
    const int m=a.rows(), n=bt.rows(), kg=1+(a.cols()-1)/128, ng=1+(n-1)/128;
    require(sb.cols()==kg,"expected one scale per K group");
    mode kind;
    if (tag==group_k::k128_col_a) {
        require(sa.rows()==kg && sa.cols()==m && sb.rows()==ng,"expected [kg,M] and [ng,kg]");
        kind=mode::column_a;
    } else {
        require(tag==group_k::k128 && sa.rows()==m && sa.cols()==kg &&
                (sb.rows()==ng || sb.rows()==n),"expected [M,kg] and [ng,kg] or [N,kg]");
        kind=sb.rows()==ng ? mode::block : mode::vectors;
    }
    detail::validate(span(out),{span(a),span(bt),span(sa),span(sb)},stream);
    detail::dispatch<true>(a,bt,out,{sa.raw_ptr,sb.raw_ptr,kind,kg},tiles,stream);
    return;
}

template<detail::floating_output D>
inline void launch(matrix<int8> a, matrix<int8> bt, matrix<D> out, matrix<float> sa, matrix<float> sb,
                   hipStream_t stream=nullptr) {
    using detail::span;
    const int tiles=detail::dimensions(a,bt,out);
    const int kg=1+(a.cols()-1)/128;
    if (kg>1 && sa.cols()==kg && sb.cols()==kg)
        return launch(a,bt,out,sa,sb,group_k::k128,stream);
    const bool tensor=sa.rows()==1 && sb.cols()==1;
    detail::require(sa.cols()==1 && sb.rows()==1 &&
                    (tensor || (sa.rows()==a.rows() && sb.cols()==bt.rows())),"invalid T/R scales");
    detail::validate(span(out),{span(a),span(bt),span(sa),span(sb)},stream);
    const auto kind=tensor ? detail::mode::tensor : detail::mode::row;
    detail::dispatch<false>(a,bt,out,{sa.raw_ptr,sb.raw_ptr,kind,kg},tiles,stream);
    return;
}
} // namespace hk_int8
