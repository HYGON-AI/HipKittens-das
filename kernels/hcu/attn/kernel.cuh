// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "long.cuh"
#include <algorithm>
#include <optional>
#include <tuple>

namespace hk_ops::attention {
namespace detail {
template<class To, class From>
__device__ inline void columns(To& out, const From& in) {
#ifdef KITTENS_GFX936
    kittens::detail::convert_layout(out,in);
#else
    out=in;
#endif
    return;
}

// Four adjacent lanes own four rows of four 16-bit words. Exchange the low
// and high column bits in turn. Both permutations stay within the quad.
__device__ inline uint64_t quad_transpose(uint64_t x) {
    unsigned a=x, b=x>>32, u=laneid()&3;
    unsigned even=(a&65535)|(b<<16), odd=(a>>16)|(b&0xffff0000);
    unsigned keep=(u&1)?odd:even, send=(u&1)?even:odd;
    unsigned recv=arch::swap_neighbor_lanes(send);
    unsigned z0=(u&1)?recv:keep, z1=(u&1)?keep:recv;
    unsigned lo=(z0&65535)|(z1<<16), hi=(z0>>16)|(z1&0xffff0000);
    unsigned other=std::bit_cast<unsigned>(arch::permute_row<0x4e>(std::bit_cast<float>((u&2)?lo:hi)));
    return (uint64_t((u&2)?hi:other)<<32)|((u&2)?other:lo);
}

// One shared slot per CTA. Each wave loads both K and V^T as row fragments.
// For D=128 even a naturally aligned input supports a 16-byte memcpy.
template<class T, int D, int Q, bool Aligned>
struct Pipeline {
    static constexpr int K = D<=64 ? 64 : 32;
    static constexpr int width = Aligned || D==128 ? 8 : 4;
    static constexpr int packets = K*D/(threads*width);
    static_assert(packets*threads*width==K*D);
    static constexpr bool reorder = D==128 || (D==64 && Q==16 && Aligned);
    using Panel = st<T,K,32>;
    using VP = st<T,32,32>;
    struct Cache {
        Panel k[D/32];
        VP v[(D/32)*(K/32)];
    };
    struct alignas(2*width) Chunk { uint64_t bits[width/4]; };
    Chunk key[packets], val[packets];

    // Spread the two 8-byte LDS writes over distinct banks, preserving V quads.
    __device__ static int key_index(int t) {
        if constexpr (reorder)
            return (t&3)+((t>>2)&3)*(D/8)+((t>>4)%(D/32))*4+t/(D/2)*(D/2);
        return t;
    }
    __device__ static int value_index(int t) {
        if constexpr (reorder) return t^(((t&8)!=0)!=((t&D)!=0)?(D+8):0);
        return t;
    }

    template<bool Interior>
    __device__ void fetch(const auto& p, int b, int hk, int start) {
        size_t offset=((size_t(b)*p.nk+start)*p.hk+hk)*D;
#pragma unroll
        for (int i=0; i<packets; ++i) {
            int t=i*threads+threadIdx.x;
            // Rematerialize large-tile indices to bound VGPR lifetimes.
#ifdef KITTENS_GFX936
            if constexpr (D==256) asm volatile("" : "+v"(t));
#else
            if constexpr (D==256) asm volatile("" : "+v"(t));
#endif
            int g=value_index(t)/4;
            int rk=key_index(t)/(D/width), ck=key_index(t)*width%D;
            int rv=(g/(D/width))*4+t%4, cv=g*width%D;
            if (Interior || start+rk<p.nk) {
                auto x=p.k+offset+size_t(rk)*D*p.hk+ck;
                __builtin_memcpy(&key[i],__builtin_assume_aligned(x,Aligned?16:2),2*width);
            } else key[i]={};
            if (Interior || start+rv<p.nk) {
                auto x=p.v+offset+size_t(rv)*D*p.hk+cv;
                __builtin_memcpy(&val[i],__builtin_assume_aligned(x,Aligned?16:2),2*width);
            } else val[i]={};
        }
        return;
    }

    __device__ void commit(Cache& sm) const {
#pragma unroll
        for (int i=0; i<packets; ++i) {
            int t=i*threads+threadIdx.x;
            if constexpr (D==256) asm volatile("" : "+v"(t));
            int rk=key_index(t)/(D/width), ck=key_index(t)*width%D;
#pragma unroll
            for (int j=0; j<width/4; ++j) {
                int off=Panel::index(rk*32+ck%32+4*j);
                __builtin_memcpy(__builtin_assume_aligned(sm.k[ck/32].data+off,8),&key[i].bits[j],8);
                int r=(value_index(t)/4)*width%D+4*j+(t&3), c=value_index(t)/(4*(D/width))*4;
                auto y=quad_transpose(val[i].bits[j]);
                auto dst=sm.v[(r/32)*(K/32)+c/32].data+VP::index(r%32*32+c%32);
                __builtin_memcpy(__builtin_assume_aligned(dst,8),&y,8);
            }
        }
        return;
    }
};

template<class T, class Panel>
__device__ inline void read_aligned(rt<T,16,16>& x, const Panel& a, int j, int d) {
    static_assert(Panel::index(512)==512);
    int idx=Panel::index((laneid()&15)*32+(laneid()>>4)*4+16*d);
    __builtin_memcpy(x.tiles[0][0].data,__builtin_assume_aligned(a.data+idx+j*512,8),8);
    return;
}

template<class T, int D, int Q, bool Aligned>
__global__ __launch_bounds__(threads) void forward(Args<T> p) {
    using Loader = Pipeline<T,D,Q,Aligned>;
    using Cache = typename Loader::Cache;
    constexpr int K=Loader::K;
    static_assert(sizeof(Cache)==4*K*D && sizeof(Cache)<=65536);
    __shared__ Cache sm;
    const int nb=(p.nq+Q*4-1)/(Q*4), b=blockIdx.x/(nb*p.h), u=blockIdx.x%(nb*p.h);
    const int h=p.descending ? u%p.h : u/nb, hk=h/(p.h/p.hk);
    const int start=(p.descending ? nb-1-u/p.h : u%nb)*(4*Q);
    const int first=start+__builtin_amdgcn_readfirstlane(warpid())*Q;
    // All waves use the CTA's first row for the barrier-uniform interior.
    const int end=p.causal ? min(p.nk,start+Q*4+p.offset) : p.nk;
    const int full=max(0,min(p.nk,p.causal?start+p.offset+1:p.nk))/K*K;
    rt<T,Q,D> query;
#pragma unroll
    for (int i=0; i<Q/16; ++i)
#pragma unroll
        for (int j=0; j<D/16; ++j) {
            int r=first+i*16+laneid()%16, d=j*16+laneid()/16*4;
            T vals[4]={};
            if (r<p.nq) {
                auto x=p.q+((size_t(b)*p.nq+r)*p.h+h)*D+d;
                __builtin_memcpy(vals,__builtin_assume_aligned(x,Aligned?8:2),8);
            }
#pragma unroll
            for (int s=0; s<4; ++s) query.tiles[i][j].slot(s)=vals[s];
        }

    using Vec=rv_fl<Q,ortho_l>;
    rt_fl<D,Q,Acc> o{};
    Vec m,l;
    neg_infty(m);
    zero(l);
    // Bound live K/V fragments in both D=256 fallback paths.
    auto consume=[&](int base, auto interior) {
        // Transposed scores K Q^T. Keep the output in native MMAC slots.
        rt_fl<K,Q,Acc> raw{};
#pragma unroll
        for (int j=0; j<K/16; ++j)
#pragma unroll
            for (int d=0; d<D/16; ++d) {
                rt<T,16,16> key;
                read_aligned(key,sm.k[d/2],j,d%2);
#pragma unroll
                for (int i=0; i<Q/16; ++i) {
                    auto& f=raw.tiles[j][i];
                    mma_ABt_base(f,key.tiles[0][0],query.tiles[i][d],f);
                }
                if constexpr (D==256) if (d%2) arch::schedule_boundary();
            }
        rt_fl<K,Q,col_l> score;
        columns(score,raw);
        mul(score,score,p.scale*1.4426950408889634f);
        if constexpr (!decltype(interior)::value) {
            lower_fill(score,score,p.nk-base,-INFINITY);
            if (p.causal) triu(score,score,first+p.offset-base,-INFINITY);
        }
        Vec next,alpha,safe;
#pragma unroll
        for (int i=0; i<Q/16; ++i) {
            float mx=score.tiles[0][i].slot(0);
#pragma unroll
            for (int j=0; j<K/16; ++j)
#pragma unroll
                for (int s=0; s<4; ++s)
                    if (j || s) mx=__builtin_fmaxf(mx,score.tiles[j][i].slot(s));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,laneid()^32));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,laneid()^16));
            next.slot(i)=__builtin_fmaxf(mx,m.slot(i));
        }
#pragma unroll
        for (int i=0; i<Q/16; ++i) {
            float a=m.slot(i), z=next.slot(i);
            safe.slot(i)=z==-INFINITY?0.f:z;
            alpha.slot(i)=a==z?1.f:exp2f(a-z);
        }
        m=next;
        mul(l,l,alpha);
        sub_col(score,score,safe);
        kittens::exp2(score,score);
        col_sum(l,score,l);
        rt<T,K,Q,col_l> pn;
#pragma unroll
        for (int j=0; j<K/16; ++j)
#pragma unroll
            for (int i=0; i<Q/16; ++i)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=score.tiles[j][i];
                    auto z=probability_pair<T>(f.slot(s),f.slot(s+1));
                    __builtin_memcpy(&pn.tiles[j][i].data[s/2],&z,4);
                }
#ifdef KITTENS_GFX936
        // Native slot s holds query column 4*s + lane/16.
#pragma unroll
        for (int i=0; i<Q/16; ++i)
#pragma unroll
            for (int s=0; s<4; ++s) {
                auto a=arch::from_lane(alpha.slot(i),(laneid()&48)+4*s+(laneid()>>4));
#pragma unroll
                for (int d=0; d<D/16; ++d) o.tiles[d][i].slot(s)*=a;
            }
#else
        mul_col(o,o,alpha);
#endif
#pragma unroll
        for (int d=0; d<D/16; ++d) {
#pragma unroll
            for (int j=0; j<K/16; ++j) {
                rt<T,16,16> x;
                read_aligned(x,sm.v[(d/2)*(K/32)+j/2],d%2,j%2);
#pragma unroll
                for (int i=0; i<Q/16; ++i) {
                    auto& f=o.tiles[d][i];
                    mma_ABt_base(f,x.tiles[0][0],pn.tiles[j][i],f);
                }
            }
            if constexpr (D==256) if (d%2) arch::schedule_boundary();
        }
        return;
    };

    if (full>0) {
        Loader init;
        init.template fetch<true>(p,b,hk,0);
        init.commit(sm);
        __syncthreads();
#pragma unroll 1
        for (int base=0; base+K<full; base+=K) {
            Loader next;
            next.template fetch<true>(p,b,hk,base+K);
            arch::schedule_boundary();
            consume(base,std::true_type{});
            arch::schedule_boundary();
            __syncthreads();
            next.commit(sm);
            __syncthreads();
        }
        consume(full-K,std::true_type{});
        __syncthreads();
    }
#pragma unroll 1
    for (int base=full; base<end; base+=K) {
        Loader now;
        now.template fetch<false>(p,b,hk,base);
        now.commit(sm);
        __syncthreads();
        consume(base,std::false_type{});
        __syncthreads();
    }

#pragma unroll
    for (int i=0; i<Q/16; ++i) {
        int r=first+Vec::index(i,0);
        float z=l.slot(i);
        if (p.lse && Vec::writer() && r<p.nq)
            p.lse[size_t(b*p.h+h)*p.nq+r]=z==0?-INFINITY:m.slot(i)*0.6931471805599453f+logf(z);
        if (z==0) l.slot(i)=1;
    }
    rt_fl<D,Q,col_l> co;
    columns(co,o);
    rt_fl<Q,D> res;
    transpose(res,co);
    div_row(res,res,l);
#pragma unroll
    for (int i=0; i<Q/16; ++i)
#pragma unroll
        for (int j=0; j<D/16; ++j) {
            int r=first+16*i+laneid()%16;
            if (r>=p.nq) continue;
            T vals[4];
#pragma unroll
            for (int s=0; s<4; ++s)
                vals[s]=base_types::convertor<T,float>::convert(res.tiles[i][j].slot(s));
            auto out=p.o+((size_t(b)*p.nq+r)*p.h+h)*D+16*j+4*(laneid()/16);
            if (!(reinterpret_cast<uintptr_t>(p.o)&7)) {
                __builtin_memcpy(__builtin_assume_aligned(out,8),vals,8);
            } else {
#pragma unroll
                for (int s=0; s<4; ++s) {
                    out[s]=vals[s];
                    asm volatile("":::"memory"); // Keep unaligned stores scalar.
                }
            }
        }
    return;
}

// Windowed and packed launches have a distinct kernel ABI. Keep the dense
// entry independent of prefix loads, window bounds and their register lifetimes.
template<class T, int D, int Q, bool Aligned>
__global__ __launch_bounds__(threads) void forward(WindowArgs<T> p) {
    using Loader = Pipeline<T,D,Q,Aligned>;
    using Cache = typename Loader::Cache;
    constexpr int K=Loader::K;
    static_assert(sizeof(Cache)==4*K*D && sizeof(Cache)<=65536);
    __shared__ Cache sm;
    constexpr int span=4*Q, fold=1;
    const int nh=p.h, w=__builtin_amdgcn_readfirstlane(warpid());
    int b,start,head;
    if (!slice<D>(p,span,nh,b,head,start)) return;
    int h=head*fold+w%fold;
    // Union for the loop, intersection for unmasked interior tiles.
    int last=min(p.nq,start+span)-1;
    int lo=max(0,start+p.diag_lo);
    int begin=lo>=p.nk ? p.nk : lo/K*K;
    int end=min(p.nk,last+p.diag_hi+1);
    int lower=last+p.diag_lo;
    int full=max(0,min(p.nk,start+p.diag_hi+1))/K*K;
    const int hk=h/(p.h/p.hk), first=start+w/fold*Q;
    rt<T,Q,D> query;
#pragma unroll
    for (int i=0; i<Q/16; ++i)
#pragma unroll
        for (int j=0; j<D/16; ++j) {
            int r=first+i*16+laneid()%16, d=j*16+laneid()/16*4;
            T vals[4]={};
            if (r<p.nq) {
                auto x=p.q+((size_t(b)*p.nq+r)*p.h+h)*D+d;
                __builtin_memcpy(vals,__builtin_assume_aligned(x,Aligned?8:2),8);
            }
#pragma unroll
            for (int s=0; s<4; ++s) query.tiles[i][j].slot(s)=vals[s];
        }

    using Vec=rv_fl<Q,ortho_l>;
    rt_fl<D,Q,Acc> o{};
    Vec m,l;
    neg_infty(m);
    zero(l);
    // Bound live K/V fragments in both D=256 fallback paths.
    auto consume=[&](int base, auto interior) {
        // Transposed scores K Q^T. Keep the output in native MMAC slots.
        rt_fl<K,Q,Acc> raw{};
#pragma unroll
        for (int j=0; j<K/16; ++j)
#pragma unroll
            for (int d=0; d<D/16; ++d) {
                rt<T,16,16> key;
                read_aligned(key,sm.k[d/2],j,d%2);
#pragma unroll
                for (int i=0; i<Q/16; ++i) {
                    auto& f=raw.tiles[j][i];
                    mma_ABt_base(f,key.tiles[0][0],query.tiles[i][d],f);
                }
                if constexpr (D==256) if (d%2) arch::schedule_boundary();
            }
        rt_fl<K,Q,col_l> score;
        columns(score,raw);
        mul(score,score,p.scale*1.4426950408889634f);
        if (!decltype(interior)::value || base<lower) {
            int lane=laneid();
            asm volatile("" : "+v"(lane));
#pragma unroll
            for (int i=0; i<Q/16; ++i) {
                int q=first+16*i-base+(lane&15);
                int hi=min(p.nk-base,q+p.diag_hi+1)-4*(lane>>4);
                int lo=q+p.diag_lo-4*(lane>>4);
#pragma unroll
                for (int j=0; j<K/16; ++j)
#pragma unroll
                    for (int z=0; z<4; ++z)
                        if (16*j+z<lo || 16*j+z>=hi) score.tiles[j][i].slot(z)=-INFINITY;
            }
        }
        Vec next,alpha,safe;
#pragma unroll
        for (int i=0; i<Q/16; ++i) {
            float mx=score.tiles[0][i].slot(0);
#pragma unroll
            for (int j=0; j<K/16; ++j)
#pragma unroll
                for (int s=0; s<4; ++s)
                    if (j || s) mx=__builtin_fmaxf(mx,score.tiles[j][i].slot(s));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,laneid()^32));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,laneid()^16));
            next.slot(i)=__builtin_fmaxf(mx,m.slot(i));
        }
#pragma unroll
        for (int i=0; i<Q/16; ++i) {
            float a=m.slot(i), z=next.slot(i);
            safe.slot(i)=z==-INFINITY?0.f:z;
            alpha.slot(i)=a==z?1.f:exp2f(a-z);
        }
        m=next;
        mul(l,l,alpha);
        sub_col(score,score,safe);
        kittens::exp2(score,score);
        col_sum(l,score,l);
        rt<T,K,Q,col_l> pn;
#pragma unroll
        for (int j=0; j<K/16; ++j)
#pragma unroll
            for (int i=0; i<Q/16; ++i)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=score.tiles[j][i];
                    auto z=probability_pair<T>(f.slot(s),f.slot(s+1));
                    __builtin_memcpy(&pn.tiles[j][i].data[s/2],&z,4);
                }
#ifdef KITTENS_GFX936
        // Native slot s holds query column 4*s + lane/16.
#pragma unroll
        for (int i=0; i<Q/16; ++i)
#pragma unroll
            for (int s=0; s<4; ++s) {
                auto a=arch::from_lane(alpha.slot(i),(laneid()&48)+4*s+(laneid()>>4));
#pragma unroll
                for (int d=0; d<D/16; ++d) o.tiles[d][i].slot(s)*=a;
            }
#else
        mul_col(o,o,alpha);
#endif
#pragma unroll
        for (int d=0; d<D/16; ++d) {
#pragma unroll
            for (int j=0; j<K/16; ++j) {
                rt<T,16,16> x;
                read_aligned(x,sm.v[(d/2)*(K/32)+j/2],d%2,j%2);
#pragma unroll
                for (int i=0; i<Q/16; ++i) {
                    auto& f=o.tiles[d][i];
                    mma_ABt_base(f,x.tiles[0][0],pn.tiles[j][i],f);
                }
            }
            if constexpr (D==256) if (d%2) arch::schedule_boundary();
        }
        return;
    };

    if (full>begin) {
        Loader init;
        init.template fetch<true>(p,b,hk,begin);
        init.commit(sm);
        __syncthreads();
#pragma unroll 1
        for (int base=begin; base+K<full; base+=K) {
            Loader next;
            next.template fetch<true>(p,b,hk,base+K);
            arch::schedule_boundary();
            consume(base,std::true_type{});
            arch::schedule_boundary();
            __syncthreads();
            next.commit(sm);
            __syncthreads();
        }
        consume(full-K,std::true_type{});
        __syncthreads();
    }
#pragma unroll 1
    for (int base=max(begin,full); base<end; base+=K) {
        Loader now;
        now.template fetch<false>(p,b,hk,base);
        now.commit(sm);
        __syncthreads();
        consume(base,std::false_type{});
        __syncthreads();
    }

#pragma unroll
    for (int i=0; i<Q/16; ++i) {
        int r=first+Vec::index(i,0);
        float z=l.slot(i);
        if (p.lse && Vec::writer() && r<p.nq)
            p.lse[(size_t(b)*p.h+h)*p.ld+r]=z==0?-INFINITY:m.slot(i)*0.6931471805599453f+logf(z);
        if (z==0) l.slot(i)=1;
    }
    rt_fl<D,Q,col_l> co;
    columns(co,o);
    rt_fl<Q,D> res;
    transpose(res,co);
    div_row(res,res,l);
#pragma unroll
    for (int i=0; i<Q/16; ++i)
#pragma unroll
        for (int j=0; j<D/16; ++j) {
            int r=first+16*i+laneid()%16;
            if (r>=p.nq) continue;
            T vals[4];
#pragma unroll
            for (int s=0; s<4; ++s)
                vals[s]=base_types::convertor<T,float>::convert(res.tiles[i][j].slot(s));
            auto out=p.o+((size_t(b)*p.nq+r)*p.h+h)*D+16*j+4*(laneid()/16);
            if (!(reinterpret_cast<uintptr_t>(p.o)&7)) {
                __builtin_memcpy(__builtin_assume_aligned(out,8),vals,8);
            } else {
#pragma unroll
                for (int s=0; s<4; ++s) {
                    out[s]=vals[s];
                    asm volatile("":::"memory"); // Keep unaligned stores scalar.
                }
            }
        }
    return;
}

template<int D, int Q, bool Aligned, class T, template<class> class Params>
inline void submit(Params<T> p, int b, hipStream_t stream) {
    int64_t blocks;
    if constexpr (std::is_same_v<Params<T>,WindowArgs<T>>) blocks=grid(p,4*Q,p.h);
    else blocks=int64_t(b)*p.h*((int64_t(p.nq)+4*Q-1)/(4*Q));
    hk_ops::detail::require(blocks<=INT_MAX,"attention grid too large");
    forward<T,D,Q,Aligned><<<int(blocks),threads,0,stream>>>(p);
    HK_CHECK(hipGetLastError());
    return;
}

template<class T, class Params=Args<T>>
inline void dispatch(Params p, int b, int d, bool aligned, bool use_long, hipStream_t stream) {
    int nq=p.nq, nk=p.nk;
    bool causal=p.causal;
    if (use_long) {
        if (d==64) return long_kv::submit<64,32>(p,b,stream);
        if (d==256) return long_kv::submit<256,16>(p,b,stream);
        if (nq<512) return long_kv::submit<128,16>(p,b,stream);
        return long_kv::submit<128,32>(p,b,stream);
    }
    if (d==32) {
        if (aligned) submit<32,16,true>(p,b,stream);
        else submit<32,16,false>(p,b,stream);
    } else if (d==64) {
#ifdef KITTENS_GFX938
        if (aligned && nq==nk && nq>=2048) return submit<64,32,true>(p,b,stream);
#endif
        if (aligned) submit<64,16,true>(p,b,stream);
        else submit<64,16,false>(p,b,stream);
    } else if (d==128) {
        if (nq==nk && (nq>=2048 || (!causal && nq>=512))) submit<128,32,false>(p,b,stream);
        else submit<128,16,false>(p,b,stream);
    } else {
        if (aligned) submit<256,16,true>(p,b,stream);
        else submit<256,16,false>(p,b,stream);
    }
    return;
}
} // namespace detail

// Dense B,N,H,D. Inputs, dot products and scaled logits must be finite.
// The causal window includes k <= q + causal_offset. Empty rows emit 0 and -Inf.
template<class T>
requires (std::is_same_v<T,kittens::bf16> || std::is_same_v<T,kittens::half>)
inline void launch(tensor<T> q, tensor<T> k, tensor<T> v, tensor<T> out,
                   bool causal=false, int64_t causal_offset=0,
                   std::optional<float> scale=std::nullopt, tensor<float> lse={},
                   hipStream_t stream=nullptr) {
    using hk_ops::detail::require;
    require(q.rank()==4 && k.rank()==4 && q.matches(out) && k.matches(v),
            "expected Q/O and K/V pairs in B,N,H,D layout");
    int b=q.dim(0), nq=q.dim(1), nk=k.dim(1), h=q.dim(2), hk=k.dim(2), d=q.cols();
    require(b==k.dim(0) && d==k.cols() && h%hk==0,"incompatible attention heads or shapes");
    require(d==32 || d==64 || d==128 || d==256,"unsupported attention head dimension");
    require(!lse || ((lse.rank()==3 || (lse.rank()==4 && lse.dim(2)==1)) &&
            lse.dim(0)==b && lse.dim(1)==h && lse.cols()==nq),"expected LSE [B,H,Nq] or [B,H,1,Nq]");
    require(causal || causal_offset==0,"causal offset requires causal attention");
    // Leave room for the rounded block end and signed diagonal arithmetic.
    require(nq<=(1<<28) && nk<=(1<<28) && int64_t(b)*h*nq<=INT_MAX,"attention index overflow");
    int offset=int(std::clamp(causal_offset,-int64_t(nq),int64_t(nk)));
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    require(std::isfinite(factor),"attention scale must be finite");
    hk_ops::detail::validate<T>(stream,{q,k,v},{out},lse);
    bool aligned=((q.address()|k.address()|v.address())&15)==0;
    bool descending=causal && nq==nk && nq>=512 && (d==64 || d==128);
    detail::Args<T> p{q.data(),k.data(),v.data(),out.data(),lse.data(),
                      nq,nk,h,hk,offset,causal,descending,factor};
    bool use_long=aligned && !(out.address()&15) && d!=32 && nk>=1024 &&
        int64_t(hk)*d*2*(8192/d)<=UINT32_MAX;
    // Instantiate both existing dispatch paths before the wide Q kernels.
    // Interleaving them changes register allocation in gfx938 fallback kernels.
    constexpr auto paths=std::make_tuple(&detail::dispatch<kittens::bf16>,
                                         &detail::dispatch<kittens::half>);
    if (use_long && d==256 && nq>=512)
        return detail::long_kv::submit<256,32>(p,b,stream);
    return std::get<decltype(&detail::dispatch<T>)>(paths)(p,b,d,aligned,use_long,stream);
}

namespace detail {
template<class T>
inline void submit_window(WindowArgs<T> p, int d, hipStream_t stream) {
    bool aligned=((uintptr_t(p.q)|uintptr_t(p.k)|uintptr_t(p.v))&15)==0;
    bool use_long=aligned && !(uintptr_t(p.o)&15) && d!=32 && (d!=64 || p.nk>=256) &&
        int64_t(p.hk)*16384<=UINT32_MAX;
    if (use_long && d==256 && p.nq>=512)
        return long_kv::submit<256,32>(p,p.batch,stream);
    dispatch<T,WindowArgs<T>>(p,p.batch,d,aligned,use_long,stream);
}
} // namespace detail

// Inclusive window around q+causal_offset. Causality always caps the right radius at zero.
template<class T>
inline void launch(tensor<T> q, tensor<T> k, tensor<T> v, tensor<T> out, window win,
                   bool causal=false, int64_t causal_offset=0,
                   std::optional<float> scale=std::nullopt, tensor<float> lse={},
                   hipStream_t stream=nullptr) {
    if (win.left<0 && win.right<0)
        return launch(q,k,v,out,causal,causal_offset,scale,lse,stream);
    using hk_ops::detail::require;
    require(q.rank()==4 && k.rank()==4 && q.matches(out) && k.matches(v),
            "expected Q/O and K/V pairs in B,N,H,D layout");
    int b=q.dim(0), nq=q.dim(1), nk=k.dim(1), h=q.dim(2), hk=k.dim(2), d=q.cols();
    require(b==k.dim(0) && d==k.cols() && h%hk==0,"incompatible attention heads or shapes");
    require(d==32 || d==64 || d==128 || d==256,"unsupported attention head dimension");
    require(!lse || ((lse.rank()==3 || (lse.rank()==4 && lse.dim(2)==1)) &&
            lse.dim(0)==b && lse.dim(1)==h && lse.cols()==nq),"expected LSE [B,H,Nq] or [B,H,1,Nq]");
    require(nq<=(1<<28) && nk<=(1<<28),"attention index overflow");
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    require(std::isfinite(factor),"attention scale must be finite");
    hk_ops::detail::validate<T>(stream,{q,k,v},{out},lse);
    int lo=win.left<0 ? -detail::diagonal_limit : detail::diagonal(causal_offset,-int64_t(win.left));
    int hi=causal ? detail::diagonal(causal_offset,0) :
            win.right<0 ? detail::diagonal_limit : detail::diagonal(causal_offset,win.right);
    detail::WindowArgs<T> p{q.data(),k.data(),v.data(),out.data(),lse.data(),
        nq,nk,h,hk,causal,false,factor,nullptr,nullptr,b,nq,nk,lo,hi};
    detail::submit_window(p,d,stream);
    return;
}

// Device prefixes are immutable and nondecreasing, starting at zero. Host
// maxima are bounds, not values to be recovered by synchronizing the stream.
template<class T>
inline void launch_varlen(tensor<T> q, std::type_identity_t<kv_view<T>> k,
                          std::type_identity_t<kv_view<T>> v, tensor<T> out,
                          prefix_view cu_seqlens_q, prefix_view cu_seqlens_k,
                          int max_seqlen_q, int max_seqlen_k, bool causal=false,
                          window win={}, std::optional<float> scale=std::nullopt,
                          tensor<float> lse={}, hipStream_t stream=nullptr) {
    using hk_ops::detail::require;
    require(q.rank()==3 && q.matches(out),"expected packed Q/O [tokens,heads,D]");
    int tq=q.dim(0), h=q.dim(1), d=q.cols(), tk=k.tokens(), hk=k.heads();
    require(d==32 || d==64 || d==128 || d==256,"unsupported attention head dimension");
    require(k.width()==d && v.width()==d && v.tokens()==tk && v.heads()==hk && h%hk==0,
            "incompatible packed KV or head ratio");
    require(tq<=(1<<28) && tk<=(1<<28) && max_seqlen_q>0 && max_seqlen_q<=(1<<28) &&
            max_seqlen_k>=0 && max_seqlen_k<=(1<<28),"invalid sequence bound");
    require(!lse || (lse.rank()==2 && lse.dim(0)==h && lse.cols()==tq),"expected LSE [H,total_q]");
    require(cu_seqlens_q.size==cu_seqlens_k.size && cu_seqlens_q.size>=2 &&
            cu_seqlens_q.size<=(1<<27)+1,"invalid prefix lengths");
    int batch=int(cu_seqlens_q.size)-1;
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    require(std::isfinite(factor),"attention scale must be finite");
    int device;
    HK_CHECK(hipGetDevice(&device));
    if (tk) hk_ops::detail::validate<T>(stream,{q,k.nonempty(),v.nonempty()},{out},lse);
    else {
        hk_ops::detail::validate<T>(stream,{q},{out},lse);
        for (auto ptr : {k.data(),v.data()})
            if (ptr) detail::check_extra(ptr,0,device,out,lse);
    }
    for (auto x : {cu_seqlens_q,cu_seqlens_k}) {
        require(uintptr_t(x.data)%alignof(int32_t)==0,"misaligned prefix");
        detail::check_extra(x.data,x.size*sizeof(int32_t),device,out,lse);
    }
    bool reverse=causal && win.left<0 && int64_t(tq)*4>=int64_t(batch)*3*max_seqlen_q;
    detail::WindowArgs<T> p{q.data(),k.data(),v.data(),out.data(),lse.data(),
        max_seqlen_q,max_seqlen_k,h,hk,causal,reverse,factor,cu_seqlens_q.data,cu_seqlens_k.data,
        batch,tq,tk,detail::radius(win.left),causal?0:detail::radius(win.right)};
    detail::submit_window(p,d,stream);
    return;
}
} // namespace hk_ops::attention

#include "paged.cuh"
