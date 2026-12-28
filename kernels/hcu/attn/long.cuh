// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "varlen.cuh"

namespace hk_ops::attention::detail {
using namespace kittens;
using Acc = kittens::detail::acc_layout;
constexpr int threads = 4 * 64;

template<class T>
struct Args {
    const T *q, *k, *v;
    T* o;
    float* lse;
    int nq, nk, h, hk, offset;
    bool causal, descending;
    float scale;
};

// Finite logits and -Inf masks give probabilities in [0,1]. The integer
// BF16 path can round both words to nearest even without NaN repair.
template<class T>
__device__ inline uint32_t probability_pair(float x, float y) {
    if constexpr (std::is_same_v<T,half>) return arch::fp16_pair_bits(x,y);
#ifdef KITTENS_GFX938
    return arch::bf16_pair_bits(x,y);
#else
    uint32_t lo=std::bit_cast<uint32_t>(x), hi=std::bit_cast<uint32_t>(y);
    return ((lo+0x7fff+((lo>>16)&1))>>16)|((hi+0x7fff+((hi>>16)&1))&0xffff0000);
#endif
}

namespace long_kv {
using Pair = float __attribute__((ext_vector_type(2)));
using Packet = unsigned short __attribute__((ext_vector_type(8)));
using Descriptor = unsigned __attribute__((ext_vector_type(4)));
using LdsByte = unsigned char __attribute__((address_space(3)));

__device__ inline Pair packed_mul(Pair a, Pair b) {
    Pair z;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(z) : "v"(a), "v"(b));
    return z;
}

__device__ inline Pair packed_add(Pair a, Pair b) {
    Pair z;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(z) : "v"(a), "v"(b));
    return z;
}

// Negative exponents below -126 need an exact power-of-two correction
// because v_exp_f32 flushes subnormal outputs.
__device__ inline float exp_scaled(float x) {
    bool tiny=x < -126.f;
    return __builtin_amdgcn_exp2f(x+(tiny?64.f:0.f))*(tiny?0x1p-64f:1.f);
}

__device__ inline float max3(float x, float y, float z) {
    float m;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(m) : "v"(x), "v"(y), "v"(z));
    return m;
}

__device__ inline float min3(float x, float y, float z) {
    float m;
    asm("v_min3_f32 %0, %1, %2, %3" : "=v"(m) : "v"(x), "v"(y), "v"(z));
    return m;
}

template<bool FromPrefix=false>
__device__ inline void dma(unsigned dst, const void* src, unsigned bytes, unsigned offset) {
    uintptr_t addr=reinterpret_cast<uintptr_t>(src);
    Descriptor s={unsigned(addr),unsigned(addr>>32),bytes,0x20000u};
    if constexpr (FromPrefix) {
#pragma unroll
        for (int j=0; j<3; ++j) s[j]=__builtin_amdgcn_readfirstlane(s[j]);
    }
    // The backend reserves M0. Save and restore it locally, and keep the
    // explicit clobber so the compiler sees the fixed-register dependency.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winline-asm"
    unsigned saved;
    asm volatile("s_mov_b32 %0, m0\n\t"
                 "s_mov_b32 m0, %1\n\t"
                 "s_nop 0\n\t"
                 "buffer_load_dwordx4 %2, %3, 0 offen lds\n\t"
                 "s_mov_b32 m0, %0"
                 : "=&s"(saved) : "s"(dst), "v"(offset), "s"(s) : "m0", "memory");
#pragma clang diagnostic pop
    return;
}

// One bit per lane, independently for each group of 16 rows. Tie the
// accumulator pairs in place on both paths to avoid a second live tile.
template<class Tile>
__device__ __forceinline__ void rescale_256(Tile& o, int i, float& l,
                                            float alpha, float sum, bool changed) {
    auto mask=__builtin_amdgcn_ballot_w64(changed);
    Pair factor={alpha,alpha}, x[32];
#pragma unroll
    for (int j=0; j<32; ++j)
        __builtin_memcpy(&x[j],&o.tiles[j%16][i].data[j/16],8);

#define HK_ATTN_PAIRS(F) \
    F(0)  F(1)  F(2)  F(3)  F(4)  F(5)  F(6)  F(7)  \
    F(8)  F(9)  F(10) F(11) F(12) F(13) F(14) F(15) \
    F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) \
    F(24) F(25) F(26) F(27) F(28) F(29) F(30) F(31)
#define HK_ATTN_MUL(j) "v_pk_mul_f32 %" #j ", %" #j ", %34\n\t"
#define HK_ATTN_REG(j) "+&v"(x[j]),
    asm volatile("s_cmp_eq_u64 %33, 0\n\t"
                 "s_cbranch_scc1 .Lunit%=\n\t"
                 HK_ATTN_PAIRS(HK_ATTN_MUL)
                 "v_fma_f32 %32, %32, %35, %36\n\t"
                 "s_branch .Ldone%=\n\t"
                 ".Lunit%=:\n\t"
                 "v_add_f32 %32, %32, %36\n\t"
                 ".Ldone%=:"
                 : HK_ATTN_PAIRS(HK_ATTN_REG) "+&v"(l)
                 : "s"(mask), "v"(factor), "v"(alpha), "v"(sum) : "scc");
#undef HK_ATTN_REG
#undef HK_ATTN_MUL
#undef HK_ATTN_PAIRS

#pragma unroll
    for (int j=0; j<32; ++j)
        __builtin_memcpy(&o.tiles[j%16][i].data[j/16],&x[j],8);
    return;
}

template<int Pending>
__device__ inline void ready() {
    asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)\n\ts_barrier" :: "n"(Pending) : "memory");
    return;
}

// Each 4 KiB quarter holds four 16x32 panels. The same lane byte address
// loads K in two row fragments, or V transposed into even/odd columns.
template<bool Key, int Segment, bool Pipe>
__device__ inline void read_quarter(Packet (&x)[4], unsigned addr) {
    constexpr int base=4096*Segment;
#define HK_READ_QUARTER(op) \
    asm volatile(op " %0, %4 offset:%5\n\t" op " %1, %4 offset:%6\n\t" \
                 op " %2, %4 offset:%7\n\t" op " %3, %4 offset:%8\n\t" \
                 "s_waitcnt lgkmcnt(%9)" \
                 : "=&v"(x[0]), "=&v"(x[1]), "=&v"(x[2]), "=&v"(x[3]) \
                 : "v"(addr), "n"(base), "n"(base+1024), "n"(base+2048), "n"(base+3072), "n"(Pipe?2:0) : "memory")
    if constexpr (Key) HK_READ_QUARTER("ds_read_b128");
    else HK_READ_QUARTER("ds_read_m32x16_b16_alt");
#undef HK_READ_QUARTER
    return;
}

// The last two packets must stay unavailable until the second wait.
__device__ inline void finish_quarter(Packet (&x)[4]) {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(x[2]), "+v"(x[3]) :: "memory");
    return;
}

// At each barrier the next quarter is readable and the current one
// can be overwritten after all waves have retired their reads.
template<int Seg=0, class F>
__device__ __forceinline__ void quarters(F f) {
    f(std::integral_constant<int,Seg>{});
    if constexpr (Seg<3) quarters<Seg+1>(f);
    return;
}

template<class T, int D, int Q, int K>
__global__ __launch_bounds__(threads) void forward_long(Args<T> p, int fold) {
    constexpr int J=K/16, I=Q/16;
    static_assert(K*D==8192 && K%32==0 && D%32==0 && (Q==16 || Q==32));
#ifdef KITTENS_GFX936
    constexpr bool native=true;
#else
    constexpr bool native=false;
#endif
#ifdef KITTENS_GFX938
    constexpr bool pipe=D==256 && Q==32;
#else
    constexpr bool pipe=native && D==256;
#endif
    __shared__ __align__(1024) unsigned char sm[16384];
    const unsigned lds=unsigned(reinterpret_cast<uintptr_t>((LdsByte*)sm));
    const int w=__builtin_amdgcn_readfirstlane(warpid());
    const int lane=laneid();
    const int span=Q*4/fold, nh=p.h/fold;
    const int nb=(p.nq+span-1)/span, b=blockIdx.x/(nb*nh), u=blockIdx.x%(nb*nh);
    const int h=(p.descending?u%nh:u/nb)*fold+w%fold, hk=h/(p.h/p.hk);
    const int start=(p.descending?nb-1-u/nh:u%nb)*span;
    const int first=start+w/fold*Q;
    // All loop bounds and barriers are uniform across the CTA.
    const int end=p.causal ? min(p.nk,start+span+p.offset) : p.nk;
    const int full=max(0,min(p.nk,p.causal?start+p.offset+1:p.nk))/K*K;
    rt<T,Q,D> query;
#pragma unroll
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int d=0; d<D/32; ++d) {
            int r=first+i*16+lane%16;
            Packet a{};
            if (r<p.nq) {
                auto src=p.q+((size_t(b)*p.nq+r)*p.h+h)*D+32*d+8*(lane>>4);
                __builtin_memcpy(&a,__builtin_assume_aligned(src,16),16);
            }
            __builtin_memcpy(query.tiles[i][2*d].data,&a,8);
            __builtin_memcpy(query.tiles[i][2*d+1].data,(const char*)&a+8,8);
        }
    using Vec=rv_fl<Q,ortho_l>;
    rt_fl<D,Q,Acc> o{};
    Vec m,l;
    neg_infty(m);
    zero(l);

    const unsigned stride=2*D*p.hk;
    const size_t origin=(size_t(b)*p.nk*p.hk+hk)*D;
    const unsigned dest=__builtin_amdgcn_readfirstlane(lds+w*1024);
    auto fetch=[&](bool key, int base, int seg) {
        // gfx936 QK^T maps physical K row 4s+q to logical 4q+s, so the
        // native score slots match the transposed col_l fragment directly.
        unsigned panel=4*seg+w;
        unsigned row,col;
        if constexpr (D==256 && Q==32) {
            // Recompute each lane offset at issue to keep it local to the DMA.
            unsigned local=lane;
            asm volatile("" : "+v"(local));
            unsigned kr=native ? 4*(local%4)+(local%16)/4 : local%16;
            row=(panel%J)*16+(key?kr:local/4);
            col=(panel/J)*32+8*(key?local/16:local%4);
        } else {
            unsigned kr=native ? 4*(lane%4)+(lane%16)/4 : lane%16;
            row=(panel%J)*16+(key?kr:lane/4);
            col=(panel/J)*32+8*(key?lane/16:lane%4);
        }
        const T* src=(key?p.k:p.v)+origin+size_t(base)*D*p.hk;
        // Limit the descriptor to this head's final row. OOB loads zero K/V.
        unsigned bytes=unsigned(min(K,p.nk-base))*stride-2*D*(p.hk-1);
        dma(dest+seg*4096,src,bytes,row*stride+2*col);
        return;
    };

    // Expose all query dependencies before the explicit drain. Otherwise
    // the compiler can insert additional VMEM waits at the first MMAC.
#pragma unroll
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int j=0; j<D/32; ++j) {
            Packet a;
            __builtin_memcpy(&a,query.tiles[i][2*j].data,8);
            __builtin_memcpy((char*)&a+8,query.tiles[i][2*j+1].data,8);
            asm volatile("" :: "v"(a) : "memory");
        }
    // Only the four ordered LDS transfers may contribute to vmcnt below.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (end>0) {
        quarters([&](auto z) { fetch(true,0,z); });
        ready<3>();
    }
#pragma unroll 1
    for (int base=0; base<end; base+=K) {
        rt_fl<K,Q,Acc> raw{};
        quarters([&](auto z) {
            Packet x[4];
            read_quarter<true,z,pipe>(x,lds+lane*16);
#pragma unroll
            for (int s=0; s<2; ++s)
#pragma unroll
                for (int j=0; j<4; ++j) {
                    if constexpr (pipe) if (s==0 && j==2) finish_quarter(x);
                    int panel=4*z+j;
                    rt_base<T,row_l> k;
                    __builtin_memcpy(k.data,(const char*)&x[j]+s*8,8);
#pragma unroll
                    for (int i=0; i<I; ++i) {
                        auto& dst=raw.tiles[panel%J][i];
                        auto& q=query.tiles[i][2*(panel/J)+s];
                        if constexpr (native) mma_ABt_base(dst,q,k,dst);
                        else mma_ABt_base(dst,k,q,dst);
                    }
                }
            ready<2>();
            fetch(false,base,z);
            return;
        });

        float scale=p.scale*1.4426950408889634f;
        if constexpr (D==256 && Q==32) asm volatile("" : "+v"(scale));
#pragma unroll
        for (int i=0; i<I; ++i)
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair v=packed_mul(Pair{f.slot(s),f.slot(s+1)},Pair{scale,scale});
                    f.slot(s)=v[0];
                    f.slot(s+1)=v[1];
                }
        if (base>=full) {
            // Keep diagonal indices local to the boundary path.
            int row=lane;
            asm volatile("" : "+v"(row));
#pragma unroll
            for (int i=0; i<I; ++i) {
                int limit=p.causal ? first+16*i+p.offset-base+1+(row&15) : INT_MAX;
                int available=min(p.nk-base,limit)-4*(row>>4);
#pragma unroll
                for (int j=0; j<J; ++j)
#pragma unroll
                    for (int s=0; s<4; ++s)
                        if (available<=16*j+s) raw.tiles[j][i].slot(s)=-INFINITY;
            }
        }
        // One query row per lane within a quadrant. Each quadrant retains
        // its own partial denominator until the final wave reduction.
        rt<T,K,Q,col_l> pn;
        Vec alpha;
#pragma unroll
        for (int i=0; i<I; ++i) {
            float mx=-INFINITY;
#pragma unroll
            for (int j=0; j<J; ++j) {
                auto& f=raw.tiles[j][i];
                mx=max3(mx,f.slot(0),f.slot(1));
                mx=max3(mx,f.slot(2),f.slot(3));
            }
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,lane^32));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,lane^16));
            float old=m.slot(i), top=__builtin_fmaxf(old,mx);
            float safe=top==-INFINITY ? 0.f : top;
            float a=old==top ? 1.f : exp_scaled(old-safe);
            alpha.slot(i)=a;
            m.slot(i)=top;
            float low=0;
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair v=packed_add(Pair{f.slot(s),f.slot(s+1)},Pair{-safe,-safe});
                    f.slot(s)=v[0];
                    f.slot(s+1)=v[1];
                    low=min3(low,v[0],v[1]);
                }
            auto exponentiate=[&](auto tiny) {
#pragma unroll
                for (int j=0; j<J; ++j)
#pragma unroll
                    for (int s=0; s<4; ++s) {
                        float& z=raw.tiles[j][i].slot(s);
                        if constexpr (decltype(tiny)::value) z=exp_scaled(z);
                        else z=__builtin_amdgcn_exp2f(z);
                    }
                return;
            };
            if (low < -126.f) exponentiate(std::true_type{});
            else exponentiate(std::false_type{});
            Pair sum={0,0};
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair pair={f.slot(s),f.slot(s+1)};
                    sum=packed_add(sum,pair);
                    auto z=probability_pair<T>(pair[0],pair[1]);
                    __builtin_memcpy(&pn.tiles[j][i].data[s/2],&z,4);
                }
            if constexpr (D==256)
                rescale_256(o,i,l.slot(i),a,sum[0]+sum[1],old!=top);
            else l.slot(i)=l.slot(i)*a+(sum[0]+sum[1]);
        }
        if constexpr (D!=256) {
#pragma unroll
            for (int i=0; i<I; ++i)
#pragma unroll
                for (int s=0; s<4; s+=2)
#pragma unroll
                    for (int d=0; d<D/16; ++d) {
                        auto& g=o.tiles[d][i];
                        Pair v=packed_mul(Pair{g.slot(s),g.slot(s+1)},Pair{alpha.slot(i),alpha.slot(i)});
                        g.slot(s)=v[0];
                        g.slot(s+1)=v[1];
                    }
        }

        // Keep the number of outstanding transfers constant even on the
        // final iteration. Redirect the unused prefetch to a valid block.
        const int following=base+K<p.nk ? base+K : 0;
        quarters([&](auto z) {
            Packet x[4];
            read_quarter<false,z,pipe>(x,lds+lane*16);
#pragma unroll
            for (int j=0; j<4; ++j) {
                if constexpr (pipe) if (j==2) finish_quarter(x);
                int panel=4*z+j;
#pragma unroll
                for (int s=0; s<2; ++s) {
                    rt_base<T,row_l> value;
                    __builtin_memcpy(value.data,(const char*)&x[j]+s*8,8);
#pragma unroll
                    for (int i=0; i<I; ++i) {
                        auto& dst=o.tiles[2*(panel/J)+s][i];
                        auto& prob=pn.tiles[panel%J][i];
                        if constexpr (native) mma_ABt_base(dst,prob,value,dst);
                        else mma_ABt_base(dst,value,prob,dst);
                    }
                }
            }
            ready<2>();
            fetch(true,following,z);
            return;
        });
    }
    ready<0>();
    // Rebuild row addresses after the drain to shorten Q32 live ranges.
    int ep_first=first, ep_lane=lane;
    if constexpr (D==256 && Q==32) {
        int tid=threadIdx.x;
        asm volatile("" : "+v"(tid));
        ep_lane=tid&63;
        ep_first=start+(tid/64)/fold*Q;
    }
#pragma unroll
    for (int i=0; i<I; ++i) {
        int r=ep_first+((D==256 && Q==32) ? 16*i+(ep_lane&15) : Vec::index(i,0));
        float z=l.slot(i);
        z+=arch::from_lane(z,ep_lane^32);
        z+=arch::from_lane(z,ep_lane^16);
        if (p.lse && ((D==256 && Q==32) ? ep_lane<16 : Vec::writer()) && r<p.nq)
            p.lse[(size_t(b)*p.h+h)*p.nq+r]=z==0 ? -INFINITY : m.slot(i)*0.6931471805599453f+logf(z);
        l.slot(i)=z==0 ? 1.f : 1.f/z;
    }
    // ALT supplies even/odd output columns in successive MMAC fragments.
#pragma unroll
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int j=0; j<D/32; ++j) {
            int r=ep_first+16*i+(ep_lane&15);
            if (r>=p.nq) continue;
            auto out=p.o+((size_t(b)*p.nq+r)*p.h+h)*D+j*32;
            T vals[8];
#pragma unroll
            for (int s=0; s<4; ++s) {
#pragma unroll
                for (int t=0; t<2; ++t) {
                    float x=o.tiles[2*j+t][i].slot(s)*l.slot(i);
                    vals[2*s+t]=base_types::convertor<T,float>::convert(x);
                }
                if constexpr (native)
                    __builtin_memcpy(__builtin_assume_aligned(out+2*(4*s+ep_lane/16),4),vals+2*s,4);
            }
            if constexpr (!native)
                __builtin_memcpy(__builtin_assume_aligned(out+8*(ep_lane/16),16),vals,16);
        }
    return;
}

// Windowed and packed launches have a distinct kernel ABI. Keep the dense
// entry independent of prefix loads, window bounds and their register lifetimes.
template<class T, int D, int Q, int K>
__global__ __launch_bounds__(threads) void forward_long(WindowArgs<T> p, int fold) {
    constexpr int J=K/16, I=Q/16;
    static_assert(K*D==8192 && K%32==0 && D%32==0 && (Q==16 || Q==32));
#ifdef KITTENS_GFX936
    constexpr bool native=true;
#else
    constexpr bool native=false;
#endif
#ifdef KITTENS_GFX938
    constexpr bool pipe=D==256 && Q==32;
#else
    constexpr bool pipe=native && D==256;
#endif
    __shared__ __align__(1024) unsigned char sm[16384];
    const unsigned lds=unsigned(reinterpret_cast<uintptr_t>((LdsByte*)sm));
    const int w=__builtin_amdgcn_readfirstlane(warpid());
    const int lane=laneid();
    const int span=Q*4/fold, nh=p.h/fold;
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
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int d=0; d<D/32; ++d) {
            int r=first+i*16+lane%16;
            Packet a{};
            if (r<p.nq) {
                auto src=p.q+((size_t(b)*p.nq+r)*p.h+h)*D+32*d+8*(lane>>4);
                __builtin_memcpy(&a,__builtin_assume_aligned(src,16),16);
            }
            __builtin_memcpy(query.tiles[i][2*d].data,&a,8);
            __builtin_memcpy(query.tiles[i][2*d+1].data,(const char*)&a+8,8);
        }
    using Vec=rv_fl<Q,ortho_l>;
    rt_fl<D,Q,Acc> o{};
    Vec m,l;
    neg_infty(m);
    zero(l);

    const unsigned stride=2*D*p.hk;
    const size_t origin=(size_t(b)*p.nk*p.hk+hk)*D;
    const unsigned dest=__builtin_amdgcn_readfirstlane(lds+w*1024);
    auto fetch=[&](bool key, int base, int seg) {
        // gfx936 QK^T maps physical K row 4s+q to logical 4q+s, so the
        // native score slots match the transposed col_l fragment directly.
        unsigned panel=4*seg+w;
        unsigned row,col;
        if constexpr (D==256 && Q==32) {
            // Recompute each lane offset at issue to keep it local to the DMA.
            unsigned local=lane;
            asm volatile("" : "+v"(local));
            unsigned kr=native ? 4*(local%4)+(local%16)/4 : local%16;
            row=(panel%J)*16+(key?kr:local/4);
            col=(panel/J)*32+8*(key?local/16:local%4);
        } else {
            unsigned kr=native ? 4*(lane%4)+(lane%16)/4 : lane%16;
            row=(panel%J)*16+(key?kr:lane/4);
            col=(panel/J)*32+8*(key?lane/16:lane%4);
        }
        const T* src=(key?p.k:p.v)+origin+size_t(base)*D*p.hk;
        // Limit the descriptor to this head's final row. OOB loads zero K/V.
        unsigned bytes=unsigned(min(K,p.nk-base))*stride-2*D*(p.hk-1);
        dma<true>(dest+seg*4096,src,bytes,row*stride+2*col);
        return;
    };

    // Expose all query dependencies before the explicit drain. Otherwise
    // the compiler can insert additional VMEM waits at the first MMAC.
#pragma unroll
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int j=0; j<D/32; ++j) {
            Packet a;
            __builtin_memcpy(&a,query.tiles[i][2*j].data,8);
            __builtin_memcpy((char*)&a+8,query.tiles[i][2*j+1].data,8);
            asm volatile("" :: "v"(a) : "memory");
        }
    // Only the four ordered LDS transfers may contribute to vmcnt below.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (begin<end) {
        quarters([&](auto z) { fetch(true,begin,z); });
        ready<3>();
    }
#pragma unroll 1
    for (int base=begin; base<end; base+=K) {
        rt_fl<K,Q,Acc> raw{};
        quarters([&](auto z) {
            Packet x[4];
            read_quarter<true,z,pipe>(x,lds+lane*16);
#pragma unroll
            for (int s=0; s<2; ++s)
#pragma unroll
                for (int j=0; j<4; ++j) {
                    if constexpr (pipe) if (s==0 && j==2) finish_quarter(x);
                    int panel=4*z+j;
                    rt_base<T,row_l> k;
                    __builtin_memcpy(k.data,(const char*)&x[j]+s*8,8);
#pragma unroll
                    for (int i=0; i<I; ++i) {
                        auto& dst=raw.tiles[panel%J][i];
                        auto& q=query.tiles[i][2*(panel/J)+s];
                        if constexpr (native) mma_ABt_base(dst,q,k,dst);
                        else mma_ABt_base(dst,k,q,dst);
                    }
                }
            ready<2>();
            fetch(false,base,z);
            return;
        });

        float scale=p.scale*1.4426950408889634f;
        if constexpr (D==256 && Q==32) asm volatile("" : "+v"(scale));
#pragma unroll
        for (int i=0; i<I; ++i)
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair v=packed_mul(Pair{f.slot(s),f.slot(s+1)},Pair{scale,scale});
                    f.slot(s)=v[0];
                    f.slot(s+1)=v[1];
                }
        if (base<lower || base>=full) {
            // Keep diagonal indices local to the boundary path.
            int row=lane;
            asm volatile("" : "+v"(row));
#pragma unroll
            for (int i=0; i<I; ++i) {
                int q=first+16*i-base+(row&15);
                int limit=q+p.diag_hi+1;
                int lo=q+p.diag_lo-4*(row>>4);
                int available=min(p.nk-base,limit)-4*(row>>4);
#pragma unroll
                for (int j=0; j<J; ++j)
#pragma unroll
                    for (int s=0; s<4; ++s)
                        if (16*j+s<lo || available<=16*j+s) raw.tiles[j][i].slot(s)=-INFINITY;
            }
        }
        // One query row per lane within a quadrant. Each quadrant retains
        // its own partial denominator until the final wave reduction.
        rt<T,K,Q,col_l> pn;
        Vec alpha;
#pragma unroll
        for (int i=0; i<I; ++i) {
            float mx=-INFINITY;
#pragma unroll
            for (int j=0; j<J; ++j) {
                auto& f=raw.tiles[j][i];
                mx=max3(mx,f.slot(0),f.slot(1));
                mx=max3(mx,f.slot(2),f.slot(3));
            }
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,lane^32));
            mx=__builtin_fmaxf(mx,arch::from_lane(mx,lane^16));
            float old=m.slot(i), top=__builtin_fmaxf(old,mx);
            float safe=top==-INFINITY ? 0.f : top;
            float a=old==top ? 1.f : exp_scaled(old-safe);
            alpha.slot(i)=a;
            m.slot(i)=top;
            float low=0;
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair v=packed_add(Pair{f.slot(s),f.slot(s+1)},Pair{-safe,-safe});
                    f.slot(s)=v[0];
                    f.slot(s+1)=v[1];
                    low=min3(low,v[0],v[1]);
                }
            auto exponentiate=[&](auto tiny) {
#pragma unroll
                for (int j=0; j<J; ++j)
#pragma unroll
                    for (int s=0; s<4; ++s) {
                        float& z=raw.tiles[j][i].slot(s);
                        if constexpr (decltype(tiny)::value) z=exp_scaled(z);
                        else z=__builtin_amdgcn_exp2f(z);
                    }
                return;
            };
            if (low < -126.f) exponentiate(std::true_type{});
            else exponentiate(std::false_type{});
            Pair sum={0,0};
#pragma unroll
            for (int j=0; j<J; ++j)
#pragma unroll
                for (int s=0; s<4; s+=2) {
                    auto& f=raw.tiles[j][i];
                    Pair pair={f.slot(s),f.slot(s+1)};
                    sum=packed_add(sum,pair);
                    auto z=probability_pair<T>(pair[0],pair[1]);
                    __builtin_memcpy(&pn.tiles[j][i].data[s/2],&z,4);
                }
            if constexpr (D==256)
                rescale_256(o,i,l.slot(i),a,sum[0]+sum[1],old!=top);
            else l.slot(i)=l.slot(i)*a+(sum[0]+sum[1]);
        }
        if constexpr (D!=256) {
#pragma unroll
            for (int i=0; i<I; ++i)
#pragma unroll
                for (int s=0; s<4; s+=2)
#pragma unroll
                    for (int d=0; d<D/16; ++d) {
                        auto& g=o.tiles[d][i];
                        Pair v=packed_mul(Pair{g.slot(s),g.slot(s+1)},Pair{alpha.slot(i),alpha.slot(i)});
                        g.slot(s)=v[0];
                        g.slot(s+1)=v[1];
                    }
        }

        // Keep the number of outstanding transfers constant even on the
        // final iteration. Redirect the unused prefetch to a valid block.
        const int following=base+K<end ? base+K : begin;
        quarters([&](auto z) {
            Packet x[4];
            read_quarter<false,z,pipe>(x,lds+lane*16);
#pragma unroll
            for (int j=0; j<4; ++j) {
                if constexpr (pipe) if (j==2) finish_quarter(x);
                int panel=4*z+j;
#pragma unroll
                for (int s=0; s<2; ++s) {
                    rt_base<T,row_l> value;
                    __builtin_memcpy(value.data,(const char*)&x[j]+s*8,8);
#pragma unroll
                    for (int i=0; i<I; ++i) {
                        auto& dst=o.tiles[2*(panel/J)+s][i];
                        auto& prob=pn.tiles[panel%J][i];
                        if constexpr (native) mma_ABt_base(dst,prob,value,dst);
                        else mma_ABt_base(dst,value,prob,dst);
                    }
                }
            }
            ready<2>();
            fetch(true,following,z);
            return;
        });
    }
    ready<0>();
    // Rebuild row addresses after the drain to shorten Q32 live ranges.
    int ep_first=first, ep_lane=lane;
    if constexpr (D==256 && Q==32) {
        int tid=threadIdx.x;
        asm volatile("" : "+v"(tid));
        ep_lane=tid&63;
        ep_first=start+(tid/64)/fold*Q;
    }
#pragma unroll
    for (int i=0; i<I; ++i) {
        int r=ep_first+((D==256 && Q==32) ? 16*i+(ep_lane&15) : Vec::index(i,0));
        float z=l.slot(i);
        z+=arch::from_lane(z,ep_lane^32);
        z+=arch::from_lane(z,ep_lane^16);
        if (p.lse && ((D==256 && Q==32) ? ep_lane<16 : Vec::writer()) && r<p.nq)
            p.lse[(size_t(b)*p.h+h)*p.ld+r]=z==0 ? -INFINITY : m.slot(i)*0.6931471805599453f+logf(z);
        l.slot(i)=z==0 ? 1.f : 1.f/z;
    }
    // ALT supplies even/odd output columns in successive MMAC fragments.
#pragma unroll
    for (int i=0; i<I; ++i)
#pragma unroll
        for (int j=0; j<D/32; ++j) {
            int r=ep_first+16*i+(ep_lane&15);
            if (r>=p.nq) continue;
            auto out=p.o+((size_t(b)*p.nq+r)*p.h+h)*D+j*32;
            T vals[8];
#pragma unroll
            for (int s=0; s<4; ++s) {
#pragma unroll
                for (int t=0; t<2; ++t) {
                    float x=o.tiles[2*j+t][i].slot(s)*l.slot(i);
                    vals[2*s+t]=base_types::convertor<T,float>::convert(x);
                }
                if constexpr (native)
                    __builtin_memcpy(__builtin_assume_aligned(out+2*(4*s+ep_lane/16),4),vals+2*s,4);
            }
            if constexpr (!native)
                __builtin_memcpy(__builtin_assume_aligned(out+8*(ep_lane/16),16),vals,16);
        }
    return;
}

template<int D, int Q, class T, template<class> class Params>
inline void submit(Params<T> p, int b, hipStream_t stream) {
    constexpr int K=8192/D;
    int fold=p.causal && (D==256 || (D==128 && Q==32)) ? 4 :
             (p.causal || p.nq<512 || p.nq%128) ? 2 : 1;
    while ((p.h/p.hk)%fold) fold/=2;
    const int span=4*Q/fold;
    int64_t blocks;
    if constexpr (std::is_same_v<Params<T>,WindowArgs<T>>) {
        blocks=grid(p,span,p.h/fold);
    } else {
        blocks=int64_t(b)*(p.h/fold)*((p.nq+span-1)/span);
        hk_ops::detail::require(blocks<=INT_MAX,"attention grid too large");
        // Wide gfx938 tiles keep the longest causal blocks first even for large KV.
        p.descending=p.causal;
        if constexpr (D==256) {
            bool dense=int64_t(p.nk)*p.hk>=65536;
#ifdef KITTENS_GFX938
            dense=dense && Q==16 && p.nk>=4096;
#endif
            if (dense) p.descending=false;
        }
    }
    forward_long<T,D,Q,K><<<int(blocks),threads,0,stream>>>(p,fold);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace long_kv
} // namespace hk_ops::attention::detail
