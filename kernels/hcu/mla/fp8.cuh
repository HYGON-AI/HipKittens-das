// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "OCP FP8 MLA requires KITTENS_GFX938"
#else
#include "kernel.cuh"

namespace hk_mla {
template<class T> concept fp8_query=detail::narrow<T> || kittens::fp8_value<T>;
template<class T> concept fp8_output=detail::narrow<T> || std::is_same_v<T,kittens::fp8e4m3>;
template<fp8_query T> inline constexpr int format=std::is_same_v<T,kittens::bf16> ? 0 :
    std::is_same_v<T,kittens::half> ? 1 : std::is_same_v<T,kittens::fp8e4m3> ? 2 : 3;

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_fp8(view<Q> q,view<K> kv,view<O> out,scales sc={},options opt={}) {
    detail::execute(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
                    {},opt,sc);
    return;
}

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_varlen_fp8(view<Q> q,view<K> kv,view<O> out,view<int> cq,view<int> ck,
                          int max_q,int max_k,scales sc={},options opt={}) {
    detail::execute(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
                    {detail::topology::packed,cq,ck,{},{},max_q,max_k},opt,sc);
    return;
}

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_paged_fp8(view<Q> q,view<K> kv,view<O> out,view<int> table,view<int> lengths,
                         int max_k,scales sc={},options opt={}) {
    detail::execute(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
                    {detail::topology::paged,{},{},table,lengths,0,max_k},opt,sc);
    return;
}

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_paged_varlen_fp8(view<Q> q,view<K> kv,view<O> out,view<int> cq,
                                view<int> table,view<int> lengths,int max_q,int max_k,scales sc={},options opt={}) {
    detail::execute(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
                    {detail::topology::paged_packed,cq,{},table,lengths,max_q,max_k},opt,sc);
    return;
}

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_paged_csr_fp8(view<Q> q,view<K> kv,view<O> out,view<int> qo_indptr,
                                 view<int> kv_indptr,view<int> kv_page_indices,view<int> kv_last_page_lens,
                                 int max_seqlen_q,int max_seqlen_k=-1,scales sc={},options opt={}) {
    detail::execute(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
        {detail::topology::paged_csr,qo_indptr,kv_indptr,kv_page_indices,kv_last_page_lens,
         max_seqlen_q,max_seqlen_k},opt,sc);
    return;
}

template<fp8_query Q,kittens::fp8_value K,fp8_output O>
inline void launch_work_v32_fp8(view<Q> q,view<K> kv,view<O> out,view<int> kv_page_indices,
        view<int> kv_last_page_lens,view<int> work_indptr,view<int> work_info_set,
        view<float> split_output={},view<float> split_lse={},scales sc={},options opt={}) {
    detail::execute_work(q.get(),kv.get(),out.get(),format<Q>,format<K>,format<O>,
        kv_page_indices,kv_last_page_lens,work_indptr,work_info_set,split_output,split_lse,opt,sc);
    return;
}
} // namespace hk_mla
#endif
