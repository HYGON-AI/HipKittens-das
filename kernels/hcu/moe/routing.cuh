// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_moe::detail {
template<bool Maximum>
__device__ inline float reduce(float x) {
#pragma unroll
    for (int j=1;j<64;j*=2) {
        float v=__shfl_xor(x,j,64);
        if constexpr (Maximum) x=__builtin_fmaxf(x,v);
        else x+=v;
    }
    return x;
}

__device__ inline float logistic(float x) {
    float z=exp_negative(-__builtin_fabsf(x));
    return (x<0.f ? z : 1.f)/(1.f+z);
}

// A strict lexicographic cursor avoids storing a K-element history, even
// for K=E. Four cached scores cover the common case of up to 256 experts.
template<class T,bool Cached>
__global__ __launch_bounds__(128) void select(const T* logits,int* ids,float* weights,
        int tokens,int e,int k,bool sigmoid,const float* bias,bool renorm,float factor) {
    int l=laneid();
    for (int64_t t=blockIdx.x*2+warpid();t<tokens;t+=gridDim.x*2) {
        const T* x=logits+t*e;
        float top=-INFINITY,total=0.f;
        float buf[4]{};
        if (!sigmoid) {
            for (int64_t i=l;i<e;i+=64) top=__builtin_fmaxf(top,float(x[i]));
            top=reduce<true>(top);
        }
        auto value=[&](int i) {
            float a=float(x[i]);
            return sigmoid ? logistic(a) : exp_negative(a-top);
        };
        if constexpr (Cached) {
#pragma unroll
            for (int j=0;j<4;++j) if (64*j+l<e) {
                buf[j]=value(64*j+l);
                total+=buf[j];
            }
        } else if (!sigmoid && !renorm) {
            for (int64_t i=l;i<e;i+=64) total+=value(int(i));
        }
        if (!sigmoid && !renorm) total=reduce<false>(total);
        float prev=INFINITY,den=0.f;
        int last=-1;
        for (int j=0;j<k;++j) {
            float best=-INFINITY;
            int winner=INT_MAX;
            auto visit=[&](int i,float raw) {
                float f=bias ? raw+bias[i] : raw;
                if ((f<prev || (f==prev && i>last)) &&
                    (f>best || (f==best && i<winner))) {
                    best=f;
                    winner=i;
                }
            };
            if constexpr (Cached) {
#pragma unroll
                for (int a=0;a<4;++a) if (64*a+l<e) visit(64*a+l,buf[a]);
            } else {
                for (int64_t i=l;i<e;i+=64) visit(int(i),value(int(i)));
            }
            prev=reduce<true>(best);
            int idx=best==prev ? winner : INT_MAX;
#pragma unroll
            for (int a=1;a<64;a*=2) idx=min(idx,__shfl_xor(idx,a,64));
            last=idx;
            float w=idx<e ? value(idx) : 0.f;
            den+=w;
            if (l==(j&63)) {
                ids[t*k+j]=idx<e ? idx : -1;
                weights[t*k+j]=w;
            }
        }
        den=renorm ? den : sigmoid ? 1.f : total;
        for (int64_t j=l;j<k;j+=64) {
            auto& w=weights[t*k+j];
            w=den>0.f ? (w/den)*factor : 0.f;
        }
    }
    return;
}
} // namespace hk_moe::detail

namespace hk_moe {
template<class T> requires (detail::narrow<T> || std::is_same_v<T,float>)
inline void topk(view<T> logits,view<int> ids,view<float> weights,router cfg={},hipStream_t st=nullptr) {
    using detail::require;
    auto x=logits.get(),i=ids.get(),w=weights.get(),b=cfg.bias.get();
    int t=x.d[0],e=x.d[1],k=i.d[1];
    bool sigmoid=cfg.mode==routing::sigmoid;
    require(x.rank==2 && i.matches({t,k}) && k<=e && w.matches({t,k}),"expected [T,E], [T,K], 1 <= K <= E");
    require((sigmoid || cfg.mode==routing::softmax) && std::isfinite(cfg.factor) &&
            (!b.rank || (sigmoid && b.matches({e}))),"expected finite factor and optional sigmoid bias[E]");
    detail::check(st,{x,b},{i,w});
    auto run=[&]<bool Cached>() {
        detail::select<T,Cached><<<detail::grid((size_t(t)+1)/2),128,0,st>>>(
            static_cast<T*>(x.ptr),static_cast<int*>(i.ptr),static_cast<float*>(w.ptr),
            t,e,k,sigmoid,static_cast<float*>(b.ptr),cfg.renormalize,cfg.factor);
    };
    if (e<=256) run.template operator()<true>();
    else run.template operator()<false>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_moe
