// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tensor.cuh"
#include "kernels/hcu/mla/kernel.cuh"
#ifdef KITTENS_GFX938
#include "kernels/hcu/mla/fp8.cuh"
#include "kernels/hcu/mla/v40.cuh"
#endif
#include <optional>

namespace hk_bridge {
struct attention {
    context ctx{};
    tensor q,kv,out,indices,last;
    tensor qo_indptr,kv_indptr;
    int max_q=1,max_k=-1;
    tensor work_indptr,work_info,split_output,split_lse;
    tensor lse,workspace;
    hk_mla::lse_layout order=hk_mla::lse_layout::token_major;
    bool causal=false;
    int window_left=-1,window_right=-1,num_kv_splits=0;
    std::optional<float> scale{};
    tensor kv_scale,q_scale,v_scale,out_scale;
    tensor query_rope,kv_rope,sink;

private:
    template<class T> hk_mla::view<T> v(const tensor& x) const {
        return x.as<T,hk_mla::view>(q.device());
    }
    hk_mla::options options(float factor,bool v40=false) const {
        using detail::require;
        require(bool(kv) && bool(out) && bool(indices),"missing cache, output or indices");
        if (work_indptr)
            require(work_info && !qo_indptr && !kv_indptr && !workspace && !num_kv_splits,
                    "invalid work schedule");
        else require(qo_indptr && kv_indptr && !work_info && !split_output && !split_lse,
                     "invalid CSR schedule");
        require(v40 ? bool(query_rope) && bool(kv_rope) : !query_rope && !kv_rope && !sink,
                "invalid RoPE or sink for this format");
        hk_mla::options opt;
        opt.stream=ctx.stream;
        opt.trusted_device_pointers=ctx.trusted_device_pointers;
        opt.lse=v<float>(lse);
        opt.lse_order=order;
        opt.workspace=v<float>(workspace);
        opt.num_kv_splits=num_kv_splits;
        opt.causal=causal;
        opt.window_left=window_left;
        opt.window_right=window_right;
        opt.scale=scale.value_or(factor);
        return opt;
    }
    void no_scales() const {
        detail::require(!kv_scale && !q_scale && !v_scale && !out_scale,"unexpected scales");
        return;
    }

public:
    // Supplying work_indptr selects the persistent entry, including zero workers.
    template<hk_mla::detail::narrow T> void v32() const {
        detail::scope guard(ctx,q);
        auto opt=options(1.f/24.f);
        no_scales();
        if (work_indptr)
            hk_mla::launch_work_v32(v<T>(q),v<T>(kv),v<T>(out),v<int>(indices),v<int>(last),
                v<int>(work_indptr),v<int>(work_info),v<float>(split_output),v<float>(split_lse),opt);
        else hk_mla::launch_paged_csr(v<T>(q),v<T>(kv),v<T>(out),v<int>(qo_indptr),v<int>(kv_indptr),
                v<int>(indices),v<int>(last),max_q,max_k,opt);
        return;
    }
#ifdef KITTENS_GFX938
    template<hk_mla::fp8_query Q,kittens::fp8_value K,hk_mla::fp8_output O>
    void v32_fp8() const {
        detail::scope guard(ctx,q);
        auto opt=options(1.f/24.f);
        hk_mla::scales sc{v<float>(kv_scale),v<float>(q_scale),v<float>(v_scale),v<float>(out_scale)};
        if (work_indptr)
            hk_mla::launch_work_v32_fp8(v<Q>(q),v<K>(kv),v<O>(out),v<int>(indices),v<int>(last),
                v<int>(work_indptr),v<int>(work_info),v<float>(split_output),v<float>(split_lse),sc,opt);
        else hk_mla::launch_paged_csr_fp8(v<Q>(q),v<K>(kv),v<O>(out),v<int>(qo_indptr),v<int>(kv_indptr),
                v<int>(indices),v<int>(last),max_q,max_k,sc,opt);
        return;
    }
    void v40() const {
        using F=kittens::fp8e4m3;
        using B=kittens::bf16;
        detail::scope guard(ctx,q);
        auto opt=options(hk_mla::defaults_v40().scale,true);
        no_scales();
        if (work_indptr)
            hk_mla::launch_work_v40(v<F>(q),v<B>(query_rope),v<F>(kv),v<B>(kv_rope),v<B>(out),
                v<int>(indices),v<int>(last),v<int>(work_indptr),v<int>(work_info),
                v<float>(split_output),v<float>(split_lse),v<float>(sink),opt);
        else hk_mla::launch_paged_csr_v40(v<F>(q),v<B>(query_rope),v<F>(kv),v<B>(kv_rope),v<B>(out),
                v<int>(qo_indptr),v<int>(kv_indptr),v<int>(indices),v<int>(last),max_q,max_k,v<float>(sink),opt);
        return;
    }
#endif
};

template<class T> inline void reduce_work_splits(context ctx,const tensor& partial,const tensor& logs,
        const tensor& out,const tensor& ptr,const tensor& final_map,const tensor& partial_map,
        const tensor& lse={},hk_mla::lse_layout order=hk_mla::lse_layout::token_major,
        const tensor& out_scale={}) {
    detail::scope guard(ctx,out);
    auto d=out.device();
    auto fp=[&](const tensor& x) { return x.as<float,hk_mla::view>(d); };
    auto ix=[&](const tensor& x) { return x.as<int,hk_mla::view>(d); };
    hk_mla::options opt;
    opt.stream=ctx.stream;
    opt.trusted_device_pointers=ctx.trusted_device_pointers;
    opt.lse_order=order;
    opt.lse=fp(lse);
    hk_mla::reduce_work_splits(fp(partial),fp(logs),out.as<T,hk_mla::view>(d),
                               ix(ptr),ix(final_map),ix(partial_map),opt,fp(out_scale));
    return;
}
} // namespace hk_bridge
