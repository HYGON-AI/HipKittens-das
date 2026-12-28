// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops_bwd/common.cuh"
#include "varlen.cuh"

namespace hk_ops::backward::fa {
using namespace kittens;
using F = arch::f32x4;
template<class T> using Frag = impl::packet<T,4>;

template<class T> struct Args {
    const T *dy, *q, *k, *v, *out;
    const float* lse;
    T *dq, *dk, *dv;
    const int32_t *cq, *ck;
    int batch, h, hk, d, n, m, tq, tk, lo, hi;
    float scale;
    int parts=1, fold=1;
    float *delta=nullptr, *tmp=nullptr;
};

struct Slice { int q,k,n,m,lo,hi; };

__device__ inline int uniform(int i) { return __builtin_amdgcn_readfirstlane(i); }

template<class T>
__device__ inline bool locate(const Args<T>& p, int b, Slice& x) {
    if (!p.cq) {
        x={b*p.n,b*p.m,p.n,p.m,p.lo,p.hi};
        return true;
    }
    int q=uniform(p.cq[b]), qe=uniform(p.cq[b+1]);
    int k=uniform(p.ck[b]), ke=uniform(p.ck[b+1]);
    if (q<0 || k<0 || qe<q || ke<k || qe>p.tq || ke>p.tk ||
        qe-q>p.n || ke-k>p.m || (!b && (q || k))) return false;
    int shift=(ke-k)-(qe-q);
    x={q,k,qe-q,ke-k,shift-p.lo,shift+p.hi};
    return true;
}

template<class T>
__device__ inline Frag<T> narrow(F f) {
    Frag<T> y;
#pragma unroll
    for (int i=0; i<4; i+=2) {
        auto z=hk_ops::softmax::wide::finite_pair<T>(f[i],f[i+1]);
        __builtin_memcpy(y.v+i,&z,4);
    }
    return y;
}

template<class T>
__device__ inline void write(T* ptr, size_t i, F f) {
    auto z=narrow<T>(f);
    __builtin_memcpy(ptr+i,z.v,8);
    return;
}

template<class T>
__device__ inline impl::packet<T,8> load8(const T* p) {
    impl::packet<T,8> v;
    if ((uintptr_t(p)&15)==0) v.read(p);
    else __builtin_memcpy(v.v,p,16);
    return v;
}

template<int D,class T>
__device__ inline float dot(const Args<T>& p, size_t row, bool live) {
    float sum=0;
#pragma unroll
    for (int i=0; i<D; i+=128) {
        int j=i+8*(threadIdx.x&15);
        if (live && j<D) {
            auto a=load8(p.dy+row*D+j), b=load8(p.out+row*D+j);
#pragma unroll
            for (int k=0; k<8; ++k) sum=fmaf(a.get(k),b.get(k),sum);
        }
    }
    return impl::wave_sum<16>(sum);
}

template<class T,int D>
__global__ __launch_bounds__(256) void prepare(Args<T> p) {
    size_t i=16*size_t(blockIdx.x)+threadIdx.x/16;
    int tokens=p.cq ? min(p.tq,max(0,p.cq[p.batch])) : p.tq;
    bool live=i<size_t(tokens)*p.h;
    float x=dot<D>(p,i,live);
    if (live && threadIdx.x%16==0) p.delta[i]=x;
    return;
}

template<class T>
__global__ __launch_bounds__(256) void join(Args<T> p, unsigned tiles) {
    // A prefix may end before the reserved capacity. Never consume
    // partials for skipped segments or overwrite the unused suffix.
    Slice z;
    if (!locate(p,blockIdx.x/tiles,z)) return;
    size_t local=(size_t(blockIdx.x%tiles)*256+threadIdx.x)*8;
    if (local>=size_t(z.m)*p.hk*p.d) return;
    size_t i=size_t(z.k)*p.hk*p.d+local;
    size_t m=size_t(p.tk)*p.hk*p.d;
    F x[2]{},y[2]{};
    for (int s=0; s<p.parts; ++s) {
        size_t pos=2*m*s+i;
#pragma unroll
        for (int k=0; k<2; ++k) {
            x[k]+=*reinterpret_cast<const F*>(p.tmp+pos+k*4);
            y[k]+=*reinterpret_cast<const F*>(p.tmp+pos+m+k*4);
        }
    }
    auto emit=[&](T* dst,F a,F b) {
        Frag<T> v[2]={narrow<T>(a),narrow<T>(b)};
        if ((uintptr_t(dst)&15)==0) __builtin_memcpy(__builtin_assume_aligned(dst,16),v,16);
        else __builtin_memcpy(dst,v,16);
        return;
    };
    emit(p.dk+i,x[0]*p.scale,x[1]*p.scale);
    emit(p.dv+i,y[0],y[1]);
    return;
}

// Native 936 slot s covers column 4*s+g. Pre-permute the right
// operand to make that column logical 4*g+s on both targets.
__device__ inline int perm(int r) {
#ifdef KITTENS_GFX936
    return (r&3)*4+(r>>2);
#else
    return r;
#endif
}

template<class T>
__device__ inline F mul(Frag<T> x, Frag<T> y, F z) {
#ifdef KITTENS_GFX936
    auto &a=x,&b=y;
#else
    auto &a=y,&b=x;
#endif
    if constexpr (std::is_same_v<T,bf16>)
        return arch::mmac(std::bit_cast<arch::i16x4>(a),std::bit_cast<arch::i16x4>(b),z);
    else
        return arch::mmac_f16(std::bit_cast<arch::f16x4>(a),std::bit_cast<arch::f16x4>(b),z);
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

// A 64-bit fragment spans two banks. The low four address bits
// distinguish sixteen rows on reads and four quads on either write.
template<int R,int D> struct Panel {
    uint64_t data[R*D/4];

    __device__ static int index(int r,int c4) {
        int low=(r&15)^((r&16)>>2)^((c4&3)<<2)^(c4&4);
        return ((r>>4)*(D/4)+c4)*16+low;
    }

    template<class T>
    __device__ Frag<T> read(int r,int c4) const {
        return std::bit_cast<Frag<T>>(data[index(r,c4)]);
    }
};

template<int B,int D,bool KV> struct Stage {
    Panel<B,D> a,b;
    Panel<D,B> at,bt;
    float lse[B],delta[B];
};

template<int B,int D> struct Stage<B,D,false> {
    Panel<B,D> a,b;
    Panel<D,B> at;
    float lse[64],delta[64];
};

template<bool KV,int D,class T>
__device__ inline void stats(const Args<T>& p,Slice z,int b,int h,int first,
                             int fold,float* lse,float* delta) {
    // Each group of sixteen lanes computes one row when capturing a graph.
    int row=threadIdx.x/16;
    int wave=KV ? 0 : int(threadIdx.x)/16;
    int head=h+wave%fold;
    int i=first+(wave/fold)*16+(threadIdx.x&15);
    size_t start=p.cq ? size_t(head)*p.tq+z.q : (size_t(b)*p.h+head)*p.n;
    int dst=wave*16+(threadIdx.x&15);
    if (KV ? threadIdx.x<16 : threadIdx.x<64) {
        lse[dst]=i<z.n ? p.lse[start+i] : -INFINITY;
        if (p.delta) delta[dst]=i<z.n ? p.delta[size_t(z.q+i)*p.h+head] : 0.f;
    }
    if (!p.delta) {
#pragma unroll
        for (int w=0; w<(KV?1:4); ++w) {
            int j=first+(w/fold)*16+row;
            size_t off=(size_t(z.q)+j)*p.h+h+w%fold;
            float x=dot<D>(p,off,j<z.n);
            if ((threadIdx.x&15)==0) delta[w*16+row]=x;
        }
    }
    return;
}

template<bool KV,int B,int D,class T>
__device__ inline void stage(Stage<B,D,KV>& sm,const Args<T>& p,Slice z,
                             int batch,int h,int step) {
    constexpr int packets=B*D/2048;
    static_assert(packets>=1 && B*D%2048==0);
    int heads=KV?p.h:p.hk, len=KV?z.n:z.m;
    size_t base=(size_t((KV?z.q:z.k)+step)*heads+h)*D;
    const T* a=KV?p.q:p.k;
    const T* b=KV?p.dy:p.v;
    impl::packet<T,8> x[packets]{}, y[packets]{};
#pragma unroll
    for (int i=0; i<packets; ++i) {
        int t=i*256+threadIdx.x;
        int r=(t/(D/2))*4+(t&3), c=(t/4)%(D/8)*8;
        if (step+r<len) {
            size_t j=base+size_t(r)*heads*D+c;
            x[i]=load8(a+j);
            y[i]=load8(b+j);
        }
    }
    __syncthreads();
    if constexpr (KV) {
#pragma unroll
        for (int i=0; i<B; i+=16)
            stats<true,D>(p,z,batch,h,step+i,1,sm.lse+i,sm.delta+i);
    }
#pragma unroll
    for (int i=0; i<packets; ++i) {
        int t=i*256+threadIdx.x;
        int r=(t/(D/2))*4+(t&3), c=(t/4)%(D/8)*8;
#pragma unroll
        for (int j=0; j<2; ++j) {
            uint64_t u,v;
            __builtin_memcpy(&u,x[i].v+4*j,8);
            __builtin_memcpy(&v,y[i].v+4*j,8);
            int at=sm.a.index(r,c/4+j), tr=sm.at.index(c+4*j+(t&3),r/4);
            sm.a.data[at]=u;
            sm.b.data[at]=v;
            sm.at.data[tr]=quad_transpose(u);
            if constexpr (KV) sm.bt.data[tr]=quad_transpose(v);
        }
    }
    __syncthreads();
    return;
}

template<class T,int D,bool KV,int B,int Width=D>
__global__ __launch_bounds__(256) void sweep(Args<T> p) {
    __shared__ Stage<B,D,KV> sm;
    constexpr int panels=D/Width, J=Width/16;
    const int wave=uniform(threadIdx.x/64), r=threadIdx.x&15, c=4*((threadIdx.x>>4)&3);
    const int fold=KV?1:p.fold, rows=64/fold;
    int grid=(KV?p.m:p.n);
    int tiles=max(1,(grid+rows-1)/rows);
    int heads=KV?p.hk:p.h/fold;
    int id=blockIdx.x/panels, panel=(blockIdx.x%panels)*Width;
    int tile=id%tiles;
    id/=tiles;
    int h0=id%heads, group=p.h/p.hk;
    id/=heads;
    int batch=KV?id/p.parts:id, part=KV?id%p.parts:0;
    Slice z;
    if (!locate(p,batch,z)) return;
    int len=KV?z.m:z.n, other=KV?z.n:z.m;
    int first=tile*rows;
    if (first>=len) return;
    int h=h0*fold+wave%fold, hk=KV?h0:h/group;
    int row=first+16*(wave/fold)+r;
    bool live=row<len;
    size_t own=((size_t(KV?z.k:z.q)+row)*(KV?p.hk:p.h)+(KV?hk:h))*D+c;
    Frag<T> x[D/16]{}, y[D/16]{};
    if (live) {
#pragma unroll
        for (int j=0; j<D/16; ++j) {
            __builtin_memcpy(x[j].v,(KV?p.k:p.q)+own+16*j,8);
            __builtin_memcpy(y[j].v,(KV?p.v:p.dy)+own+16*j,8);
        }
    }
    float lse=0,delta=0;
    if constexpr (!KV) {
        stats<false,D>(p,z,batch,h0*fold,first,fold,sm.lse,sm.delta);
        __syncthreads();
        lse=sm.lse[wave*16+r];
        delta=sm.delta[wave*16+r];
    }
    F dx[J]{},dv[KV?J:1]{};
    // Project the entire CTA band before splitting the sequence of head/tiles.
    int lo=KV?-z.hi:z.lo, hi=KV?-z.lo:z.hi;
    int low=max(0,first+lo), high=min(other,min(first+rows,len)+hi);
    int left=low/B, span=max(0,(high+B-1)/B-left);
    int64_t steps=int64_t(span)*(KV?group:1);
    int64_t from=KV?steps*part/p.parts:0;
    int64_t stop=KV?steps*(part+1)/p.parts:steps;
    if (from<stop) {
        int qhead=KV?int(from/span)+hk*group:hk;
        int step=(left+int(from%span))*B;
        for (int64_t it=from; it<stop; ++it) {
            stage<KV,B,D>(sm,p,z,batch,qhead,step);
            bool full=first+rows<=len && step+B<=other &&
                      step>=first+rows-1+lo && step+B-1<=first+hi;
#pragma unroll 1
            for (int u=0; u<B; u+=16) {
                F score{},dp{};
#pragma unroll
                for (int j=0; j<D/16; ++j) {
                    int rr=u+perm(r), col=4*j+c/4;
                    score=mul(x[j],sm.a.template read<T>(rr,col),score);
                    dp=mul(y[j],sm.b.template read<T>(rr,col),dp);
                }
                F prob{},ds{};
                auto weights=[&]<bool Interior>() {
#pragma unroll
                    for (int s=0; s<4; ++s) {
                        int i=u+c+s;
                        float l=KV?sm.lse[i]:lse, del=KV?sm.delta[i]:delta;
                        int k=step+i;
                        bool valid=l!=-INFINITY;
                        bool single=false;
                        if constexpr (!Interior) {
                            valid=valid && live && k<other && k-row>=lo && k-row<=hi;
                            int qr=KV?k:row;
                            single=min(z.m,qr+z.hi+1)-max(0,qr+z.lo)==1;
                        }
                        float diff=valid?score[s]*p.scale-l:-INFINITY;
                        float w=__builtin_amdgcn_exp2f(diff*1.4426950408889634f);
                        prob[s]=valid && single?1.f:w;
                        ds[s]=valid && !single?w*(dp[s]-del):0.f;
                    }
                    return;
                };
                if (full) weights.template operator()<true>();
                else weights.template operator()<false>();
                auto a=narrow<T>(ds), b=narrow<T>(prob);
#pragma unroll
                for (int j=0; j<J; ++j) {
                    int rr=panel+16*j+perm(r), col=(u+c)/4;
                    dx[j]=mul(a,sm.at.template read<T>(rr,col),dx[j]);
                    if constexpr (KV) dv[j]=mul(b,sm.bt.template read<T>(rr,col),dv[j]);
                }
            }
            step+=B;
            if (step==(left+span)*B) {
                step=left*B;
                ++qhead;
            }
        }
    }
    if (live) {
#pragma unroll
        for (int j=0; j<J; ++j) {
            size_t i=own+panel+16*j;
            if (KV && p.parts>1) {
                size_t stride=size_t(p.tk)*p.hk*D;
                auto dst=p.tmp+part*2*stride+i;
                *reinterpret_cast<F*>(dst)=dx[j];
                *reinterpret_cast<F*>(dst+stride)=dv[j];
            } else {
                write((KV?p.dk:p.dq),i,dx[j]*p.scale);
                if constexpr (KV) write(p.dv,i,dv[j]);
            }
        }
    }
    return;
}
} // namespace hk_ops::backward::fa
