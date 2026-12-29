// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_moe::detail {
__device__ inline float logistic(float x) {
    float z=exp_negative(-__builtin_fabsf(x));
    return (x<0.f ? z : 1.f)/(1.f+z);
}

using key_type=unsigned long long;

// Canonicalize signed zero, reverse the negative half, then break ties by ID.
// Zero is strictly below every valid key, including a score of -infinity.
__device__ inline key_type rank_key(float score,int i) {
    unsigned u=std::bit_cast<unsigned>(score);
    if ((u<<1)==0) u=0;
    unsigned rank=(u>>31) ? ~u : u^0x80000000u;
    return (key_type(rank)<<32)|~unsigned(i);
}

__device__ inline float key_score(key_type key) {
    unsigned rank=unsigned(key>>32);
    return std::bit_cast<float>(rank>>31 ? rank^0x80000000u : ~rank);
}

template<class T,int W,int Items>
__global__ __launch_bounds__(128) void select(const T* logits,int* ids,float* weights,
        int tokens,int e,int k,bool sigmoid,const float* bias,bool renorm,float factor) {
    int l=laneid()%W;
    constexpr int rows=128/W;
    for (int64_t t=blockIdx.x*rows+threadIdx.x/W;t<tokens;t+=gridDim.x*rows) {
        const T* x=logits+t*e;
        auto key=[&](int i) {
            float a=float(x[i]);
            return rank_key(bias ? logistic(a)+bias[i] : a,i);
        };
        key_type buf[Items ? Items : 1]{};
#pragma unroll
        for (int j=0;j<Items;++j)
            if (W*j+l<e) buf[j]=key(W*j+l);

        float top=0.f,den=0.f;
        key_type cursor=~key_type(0);
        for (int j=0;j<k;++j) {
            key_type best=0;
            if constexpr (Items) {
#pragma unroll
                for (int a=0;a<Items;++a) {
                    if (buf[a]<cursor && buf[a]>best) best=buf[a];
                }
            } else {
                for (int64_t i=l;i<e;i+=W) {
                    key_type candidate=key(int(i));
                    if (candidate<cursor && candidate>best) best=candidate;
                }
            }
#pragma unroll
            for (int a=1;a<W;a*=2) {
                key_type other=__shfl_xor(best,a,W);
                best=other>best ? other : best;
            }
            cursor=best;
            int idx=int(~unsigned(best));
            float f=bias ? float(x[idx]) : key_score(best);
            if (!j) top=f;
            float w=sigmoid ? logistic(f) : __builtin_isfinite(top) ? exp_negative(f-top) : 0.f;
            den+=w;
            if (l==(j%W)) {
                ids[t*k+j]=idx;
                weights[t*k+j]=w;
            }
        }
        if (!renorm) {
            den=1.f;
            if (!sigmoid && __builtin_isfinite(top)) {
                den=0.f;
                for (int64_t i=l;i<e;i+=W) den+=exp_negative(float(x[i])-top);
#pragma unroll
                for (int a=1;a<W;a*=2) den+=__shfl_xor(den,a,W);
            }
        }
        for (int64_t j=l;j<k;j+=W) {
            auto& w=weights[t*k+j];
            w=den>0.f ? (w/den)*factor : 0.f;
        }
    }
    return;
}

template<class T> requires (narrow<T> || std::is_same_v<T,float>)
inline void launch_topk(view<T> logits,view<int> ids,view<float> weights,router cfg,launch_context ctx) {
    auto x=logits.get(),i=ids.get(),w=weights.get(),b=cfg.bias.get();
    int t=x.d[0],e=x.d[1],k=i.d[1];
    bool sigmoid=cfg.mode==routing::sigmoid;
    require(x.rank==2 && i.matches({t,k}) && k<=e && w.matches({t,k}),"expected [T,E], [T,K], 1 <= K <= E");
    require((sigmoid || cfg.mode==routing::softmax) && std::isfinite(cfg.factor) &&
            (!b.rank || (sigmoid && b.matches({e}))),"expected finite factor and optional sigmoid bias[E]");
    ctx.validate({x,b},{i,w});
    auto run=[&]<int W,int Items>() {
        constexpr int rows=128/W;
        select<T,W,Items><<<grid((size_t(t)+rows-1)/rows),128,0,ctx.stream>>>(
            static_cast<T*>(x.ptr),static_cast<int*>(i.ptr),static_cast<float*>(w.ptr),
            t,e,k,sigmoid,static_cast<float*>(b.ptr),cfg.renormalize,cfg.factor);
    };
    if (e<=8) run.template operator()<8,1>();
    else if (e<=16) run.template operator()<16,1>();
    else if (e<=32) run.template operator()<32,1>();
    else if (e<=64) run.template operator()<64,1>();
    else if (e<=256) run.template operator()<64,4>();
    else run.template operator()<64,0>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_moe::detail

namespace hk_moe {
template<class T> requires (detail::narrow<T> || std::is_same_v<T,float>)
inline void topk(view<T> logits,view<int> ids,view<float> weights,router cfg={},hipStream_t st=nullptr) {
    detail::launch_topk(logits,ids,weights,cfg,{st});
    return;
}
} // namespace hk_moe
