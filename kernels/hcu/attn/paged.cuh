// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kernel.cuh"
#include "../gemm/shared/workspace.cuh"

namespace hk_ops::attention {
namespace detail {
template<class T>
struct Paged {
    const T *q, *k, *v;
    T* o;
    float* lse;
    int nq, nk, h, hk;
    bool descending;
    float scale;
    const int32_t *cq, *ck;
    int batch, ld;
    // Packed launches pass radii here. The CTA converts them to signed
    // diagonal bounds after validating its own sequence.
    int diag_lo, diag_hi;
    bool compact=false;
    const int *table;
    int cols, pages, page;
    size_t pitch;
    float* part;
    int splits;
};

// P(b)=floor(cu_q[b]/span)+b. Each difference covers ceil(length/span).
// A partial last tile or a spare tile never changes another sequence's base.
template<int D, class T>
__device__ inline bool slice(Paged<T>& p, int span, int nh, int& b, int& head, int& start) {
    int nb=(p.nq+span-1)/span;
    int idx=blockIdx.x, tile;

    auto scalar=[](int x) { return __builtin_amdgcn_readfirstlane(x); };
    head=idx%nh;
    int pos=idx/nh, q;
    b=pos/nb;
    if (p.cq) {
        if (p.compact) {
            int hi=p.batch; b=0;
            while (hi-b>1) {
                int mid=b+(hi-b)/2, x=scalar(p.cq[mid]);
                if (unsigned(x)>unsigned(p.ld)) return false;
                if (x/span+mid<=pos) b=mid; else hi=mid;
            }
        }
        q=scalar(p.cq[b]);
        int qe=scalar(p.cq[b+1]);
        if ((!b && q) || q<0 || qe<=q || qe>p.ld || qe-q>p.nq) return false;
        tile=p.compact ? pos-q/span-b : pos%nb;
        p.nq=qe-q;
        nb=(p.nq+span-1)/span;
        if (unsigned(tile)>=unsigned(nb)) return false;
    } else { q=b*p.nq; tile=pos%nb; }
    int len=scalar(p.ck[b]);
    if (!p.pages || unsigned(len)>unsigned(p.nk) || (len && (len-1)/p.page>=p.cols)) len=0;
    if (p.cols) p.table+=size_t(b)*p.pitch;
    p.nk=len;
    int shift=len-p.nq;
    p.diag_lo=shift-p.diag_lo;
    p.diag_hi=shift+p.diag_hi;
    p.q+=size_t(q)*p.h*D; p.o+=size_t(q)*p.h*D;
    if (p.part) {
        p.part+=size_t(blockIdx.y)*p.h*p.ld*(D+1);
        p.lse=p.part+size_t(p.h)*p.ld*D;
        p.part+=size_t(q)*p.h*D;
        p.lse+=q;
    } else if (p.cq) {
        if (p.lse) p.lse+=q;
    } else {
        // External dense LSE is batch-major. Only the internal partials
        // and the packed interface have a flattened token axis.
        if (p.lse) p.lse+=size_t(b)*p.h*p.nq;
        p.ld=p.nq;
    }
    b=0;
    start=__builtin_amdgcn_readfirstlane((p.descending?nb-1-tile:tile)*span);
    head=__builtin_amdgcn_readfirstlane(head);
    return true;
}

template<class T>
inline int grid(Paged<T>& p, int span, int heads) {
    int64_t rect=int64_t(p.batch)*((p.nq+span-1)/span);
    int64_t tight=int64_t(p.ld/span)+p.batch;
    p.compact=p.cq && tight<rect;
    int64_t tiles=p.compact?tight:rect;
    hk_ops::detail::require(tiles<=INT_MAX/heads,"attention grid too large");
    return int(tiles)*heads;
}

template<int K,class T>
__device__ inline void stripe(Paged<T>& p,int& begin,int& end,int& full) {
    if (p.splits>1) {
        int count=(max(0,end-begin)+K-1)/K;
        int j=blockIdx.y;
        end=min(end,begin+(count*(j+1)/p.splits)*K);
        begin+=(count*j/p.splits)*K;
        full=min(full,max(0,end)/K*K);
    }
    return;
}
template<class T, int D, int Q, bool Aligned>
struct PageLoader {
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
        (void)b;
        auto row=[&](int r) -> size_t {
            int z=start+r;
            if (z>=p.nk) return SIZE_MAX;
            int g=z/p.page, j=p.table[g];
            if (unsigned(j)>=unsigned(p.pages)) return SIZE_MAX;
            return ((size_t(j)*p.page+(z-g*p.page))*p.hk+hk)*D;
        };
#pragma unroll
        for (int i=0; i<packets; ++i) {
            int t=i*threads+threadIdx.x;
            // Rematerialize large-tile indices to bound VGPR lifetimes.
            if constexpr (D==256) asm volatile("" : "+v"(t));
            int g=value_index(t)/4;
            int rk=key_index(t)/(D/width), ck=key_index(t)*width%D;
            int rv=(g/(D/width))*4+t%4, cv=g*width%D;
            if (auto off=row(rk); off!=SIZE_MAX) {
                auto x=p.k+off+ck;
                __builtin_memcpy(&key[i],__builtin_assume_aligned(x,Aligned?16:2),2*width);
            } else key[i]={};
            if (auto off=row(rv); off!=SIZE_MAX) {
                auto x=p.v+off+cv;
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

template<class T, int D, int Q, bool Aligned>
__global__ __launch_bounds__(threads) void forward(Paged<T> p) {
    using Loader = PageLoader<T,D,Q,Aligned>;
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

namespace long_kv {
template<class T, int D, int Q, int K>
__global__ __launch_bounds__(threads) void forward_long(Paged<T> p, int fold) {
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
    if constexpr (Q==16) stripe<K>(p,begin,end,full);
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
        // A 16-row panel never crosses a page. Keep the DMA count
        // constant for an absent panel, without even reading its page ID.
        int r0=base+(panel%J)*16;
        int id=-1, u=0;
        if (r0<p.nk) {
            int g=r0/p.page;
            u=r0-g*p.page;
            uintptr_t ptr=uintptr_t(p.table+g);
            unsigned lo=__builtin_amdgcn_readfirstlane(unsigned(ptr));
            unsigned hi=__builtin_amdgcn_readfirstlane(unsigned(ptr>>32));
            uint64_t addr=(uint64_t(hi)<<32)|lo;
            asm volatile("s_load_dword %0, %1, 0x0\n\ts_waitcnt lgkmcnt(0)"
                         : "=&s"(id) : "s"(addr) : "memory");
        }
        bool ok=unsigned(id)<unsigned(p.pages);
        size_t token=ok?size_t(id)*p.page+u:0;
        const T* src=(key?p.k:p.v)+(token*p.hk+hk)*D;
        unsigned bytes=ok ? (unsigned(min(16,p.nk-r0))-1)*stride+2*D : 0;
        dma<true>(dest+seg*4096,src,bytes,(row%16)*stride+2*col);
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
            if constexpr (Q==16) if (p.part) {
                auto y=p.part+(size_t(r)*p.h+h)*D+j*32;
#pragma unroll
                for (int s=0;s<4;s++)
#pragma unroll
                    for(int t=0;t<2;t++) y[2*(native?4*s+ep_lane/16:4*(ep_lane/16)+s)+t]=o.tiles[2*j+t][i].slot(s)*l.slot(i);
                continue;
            }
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

} // namespace long_kv

// Each fragment stores a normalized FP32 row and its natural log partition.
// The outer loop is the reduction order, independent of CTA completion order.
template<class T, int D>
__global__ __launch_bounds__(D) void join_parts(Paged<T> p) {
    int h=blockIdx.x%p.h, q=blockIdx.x/p.h, j=threadIdx.x;
    size_t n=size_t(p.h)*p.ld, off=size_t(h)*p.ld+q, row=size_t(blockIdx.x)*D;
    const float* part=p.part;
    float top=-INFINITY, den=0, x=0;
    for (int s=0; s<p.splits; ++s,part+=n*(D+1)) {
        float z=part[n*D+off];
        if (z==-INFINITY) continue;
        float m=fmaxf(z,top), a=expf(top-m), b=expf(z-m);
        x=x*a+part[row+j]*b;
        den=den*a+b;
        top=m;
    }
    p.o[row+j]=base_types::convertor<T,float>::convert(den ? x/den : 0.f);
    if (!j && p.lse) {
        size_t dst=(size_t(q/p.nq)*p.h+h)*p.nq+q%p.nq;
        p.lse[dst]=den ? top+logf(den) : -INFINITY;
    }
    return;
}

inline hk_gemm::detail::Slot split_pool[16][4];

template<class T>
inline bool aligned_io(const Paged<T>& p) {
    return !((uintptr_t(p.q)|uintptr_t(p.k)|uintptr_t(p.v)|uintptr_t(p.o))&15);
}

template<int D, class T>
inline bool long_eligible(const Paged<T>& p, bool aligned) {
    return D!=32 && aligned && p.page%16==0 && int64_t(p.hk)*16384<=UINT32_MAX &&
           p.nk>=(D==64 ? 128 : D==128 ? 64 : 1);
}

template<int D, class T>
inline int bounded_splits(const Paged<T>& p, int limit, hipStream_t stream) {
    if (limit<2) return 1;
    hipStreamCaptureStatus state;
    HK_CHECK(hipStreamIsCapturing(stream,&state));
    if (state!=hipStreamCaptureStatusNone) return 1;
    int n=1;
    while (2*n<=limit) n*=2;
    constexpr size_t slot_bytes=hk_gemm::detail::max_partials*hk_gemm::detail::partial_bytes;
    while (n>1 && size_t(p.ld)*p.h*n*(D+1)*sizeof(float)>slot_bytes) n/=2;
    return n;
}

template<int D, class T, class Issue>
inline void split_launch(Paged<T>& p, Issue issue, hipStream_t stream) {
    constexpr size_t unit=hk_gemm::detail::partial_bytes;
    size_t bytes=size_t(p.ld)*p.h*p.splits*(D+1)*sizeof(float);
    hk_gemm::detail::PoolLease<split_pool> lease(stream,int((bytes+unit-1)/unit));
    p.part=reinterpret_cast<float*>(lease.data());
    issue();
    join_parts<T,D><<<p.h*p.ld,D,0,stream>>>(p);
    HK_CHECK(hipGetLastError());
    lease.release();
    return;
}

template<int D, class T>
inline int partitions(const Paged<T>& p, int fold, int extent, hipStream_t stream, int device) {
    constexpr int K=8192/D;
    if (p.cq || p.nq>4 || extent<std::max(512,8*K)) return 1;
    int cu=hk_ops::detail::checked_cu(device);
    int c=p.batch*(p.h/fold);
    int threshold=p.nq==1 ? std::max(1024,8*K) : std::max(8192,128*K);
    if (c>cu || (2*c>cu && extent<threshold)) return 1;
    return bounded_splits<D>(p,std::min({32,extent/K,(2*cu+c-1)/c}),stream);
}

template<int D, class T>
inline bool use_decode(Paged<T> p, int extent, hipStream_t stream, int device);

template<int D, class T>
inline void issue_paged(Paged<T> p, int extent, hipStream_t stream, int device) {
    if constexpr (D!=32) {
        if (long_eligible<D>(p,aligned_io(p))) {
            int fold=4;
            while ((p.h/p.hk)%fold) fold/=2;
            auto issue=[&]<int Q>() {
                int blocks=grid(p,4*Q/fold,p.h/fold);
                long_kv::forward_long<T,D,Q,8192/D><<<dim3(blocks,p.splits),threads,0,stream>>>(p,fold);
                HK_CHECK(hipGetLastError());
                return;
            };
            p.splits=partitions<D>(p,fold,extent,stream,device);
            if (p.splits>1) {
                split_launch<D>(p,[&]() { issue.template operator()<16>(); },stream);
            } else if (p.nq>=512 && (D!=64 || p.nk>=1024)) issue.template operator()<32>();
            else issue.template operator()<16>();
            return;
        }
    }
    int blocks=grid(p,64,p.h);
    forward<T,D,16,false><<<blocks,threads,0,stream>>>(p);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail

// A contiguous token pool is a page cache with one token per page.
template<class T>
class cache_view {
    T* ptr_;
    int pages_, page_, heads_, width_;
public:
    cache_view(T* ptr, int64_t pages, int64_t page, int64_t heads, int64_t width)
        : ptr_(ptr) {
        hk_ops::detail::require(pages>=0 && pages<=INT_MAX && page>0 && page<=INT_MAX &&
            heads>0 && heads<=INT_MAX && width>0 && width<=INT_MAX &&
            uintptr_t(ptr)%alignof(T)==0,"invalid cache view");
        if (pages) (void)tensor<T>{ptr,{pages,page,heads,width}};
        pages_=int(pages);
        page_=int(page);
        heads_=int(heads);
        width_=int(width);
    }
    cache_view(T* ptr, int64_t tokens, int64_t heads, int64_t width)
        : cache_view(ptr,tokens,1,heads,width) {}
    cache_view(tensor<T> x)
        : cache_view(x.data(),x.dim(0),x.rank()==4 ? x.dim(1) : 1,
                     x.dim(x.rank()==4 ? 2 : 1),x.cols()) {
        hk_ops::detail::require(x.rank()==3 || x.rank()==4,"expected rank 3 or 4 cache");
    }
    T* data() const { return ptr_; }
    int pages() const { return pages_; }
    int page_size() const { return page_; }
    int heads() const { return heads_; }
    int width() const { return width_; }
    tensor<T> nonempty() const { return {ptr_,{pages_,page_,heads_,width_}}; }
};

struct table_view {
    const int32_t* data;
    int64_t batch, cols, pitch;
};
using lengths_view=prefix_view;

namespace detail {
template<class T>
inline void submit_paged(tensor<T> q, cache_view<T> k, cache_view<T> v, tensor<T> out,
                         bool packed, prefix_view cq, table_view table, lengths_view lengths,
                         int mq, int mk, bool causal, window win, std::optional<float> scale,
                         tensor<float> lse, hipStream_t stream) {
    using hk_ops::detail::require;
    require(q.rank()==(packed ? 3 : 4) && q.matches(out),"invalid paged Q/O");
    require(table.batch>0 && table.batch<=(1<<27) && table.batch==lengths.size &&
            table.cols>=0 && table.cols<=INT_MAX && table.pitch>=table.cols,"invalid page table");
    int batch=int(table.batch), h=q.dim(q.rank()-2), d=q.cols(), hk=k.heads();
    int tq=q.rows()/h;
    require(d==32 || d==64 || d==128 || d==256,"unsupported attention head dimension");
    require(h%hk==0 && k.width()==d && v.width()==d && v.heads()==hk &&
            k.pages()==v.pages() && k.page_size()==v.page_size(),"incompatible cache or head ratio");
    require(tq<=(1<<28) && mq>0 && mq<=(1<<28) && mk>=0 && mk<=(1<<28),"invalid sequence bound");
    require(!mk || (k.pages()>0 && table.cols>=(mk-1)/k.page_size()+1),"insufficient cache or table");
    if (packed) {
        require(cq.size==batch+1,"invalid query prefix size");
        require(!lse || (lse.rank()==2 && lse.dim(0)==h && lse.cols()==tq),"expected LSE [H,total_q]");
    } else {
        require(q.dim(0)==batch,"inconsistent batch size");
        require(!lse || ((lse.rank()==3 || (lse.rank()==4 && lse.dim(2)==1)) &&
                lse.dim(0)==batch && lse.dim(1)==h && lse.cols()==mq),"expected LSE [B,H,Nq] or [B,H,1,Nq]");
    }
    float factor=scale.value_or(1.f/std::sqrt(float(d)));
    require(std::isfinite(factor),"attention scale must be finite");
    int device;
    HK_CHECK(hipGetDevice(&device));
    if (k.pages()) hk_ops::detail::validate<T>(stream,{q,k.nonempty(),v.nonempty()},{out},lse,device);
    else {
        hk_ops::detail::validate<T>(stream,{q},{out},lse,device);
        for (auto ptr : {k.data(),v.data()})
            if (ptr) check_extra(ptr,0,device,out,lse);
    }
    auto check=[&](const int32_t* ptr, size_t count) {
        require(uintptr_t(ptr)%alignof(int32_t)==0,"misaligned page metadata");
        check_extra(ptr,count*sizeof(int32_t),device,out,lse);
        return;
    };
    check(lengths.data,batch);
    if (packed) check(cq.data,batch+1);
    if (table.cols) {
        // A slice need not own the padding after its last row.
        size_t pitch=size_t(table.pitch), cols=size_t(table.cols);
        require(size_t(batch-1)<=(SIZE_MAX/sizeof(int32_t)-cols)/pitch,"table span overflow");
        check(table.data,size_t(batch-1)*pitch+cols);
    }
    int extent=mk;
    if (win.left>=0 && (causal || win.right>=0))
        extent=int(std::min<int64_t>(mk,int64_t(win.left)+(causal ? 0 : win.right)+mq));
    bool reverse=causal && win.left<0 && int64_t(tq)*4>=int64_t(batch)*3*mq;
    Paged<T> p{q.data(),k.data(),v.data(),out.data(),lse.data(),mq,mk,h,hk,reverse,factor,
               cq.data,lengths.data,batch,tq,radius(win.left),causal ? 0 : radius(win.right),
               false,table.data,int(table.cols),k.pages(),k.page_size(),size_t(table.pitch),nullptr,1};
    // Keep existing instantiations ahead of the decode kernels in both TUs.
    using BF=kittens::bf16;
    using FP=kittens::half;
    constexpr std::array bf{&issue_paged<32,BF>,&issue_paged<64,BF>,&issue_paged<128,BF>,&issue_paged<256,BF>};
    constexpr std::array fp{&issue_paged<32,FP>,&issue_paged<64,FP>,&issue_paged<128,FP>,&issue_paged<256,FP>};
    constexpr std::array small{&use_decode<32,T>,&use_decode<64,T>,&use_decode<128,T>,&use_decode<256,T>};
    int i=d==32 ? 0 : d==64 ? 1 : d==128 ? 2 : 3;
    if (small[i](p,extent,stream,device)) return;
    if constexpr (std::is_same_v<T,BF>) bf[i](p,extent,stream,device);
    else fp[i](p,extent,stream,device);
    return;
}
} // namespace detail

template<class T>
inline void launch_paged(tensor<T> q, std::type_identity_t<cache_view<T>> k,
                         std::type_identity_t<cache_view<T>> v, tensor<T> out,
                         table_view table, lengths_view seqlens_k, int max_seqlen_k,
                         bool causal=false, window win={}, std::optional<float> scale=std::nullopt,
                         tensor<float> lse={}, hipStream_t stream=nullptr) {
    detail::submit_paged(q,k,v,out,false,{},table,seqlens_k,q.dim(1),max_seqlen_k,
                         causal,win,scale,lse,stream);
    return;
}

template<class T>
inline void launch_paged_varlen(tensor<T> q, std::type_identity_t<cache_view<T>> k,
                                std::type_identity_t<cache_view<T>> v, tensor<T> out,
                                prefix_view cu_seqlens_q, table_view table, lengths_view seqlens_k,
                                int max_seqlen_q, int max_seqlen_k, bool causal=false, window win={},
                                std::optional<float> scale=std::nullopt, tensor<float> lse={},
                                hipStream_t stream=nullptr) {
    detail::submit_paged(q,k,v,out,true,cu_seqlens_q,table,seqlens_k,max_seqlen_q,max_seqlen_k,
                         causal,win,scale,lse,stream);
    return;
}
} // namespace hk_ops::attention

#include "decode.cuh"
