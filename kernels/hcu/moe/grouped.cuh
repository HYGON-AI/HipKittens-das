// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_moe::detail {
struct problem {
    const void *a,*w;
    void* out;
    const int* offsets;
    const float *sa,*sw;
    int m,n,k,e,kg,groups;
    scaling mode;
    bool column,shared_scale,fp16;
};

// At most min(m,e) first tiles cost one row each. Every extra tile
// needs BM more rows in an already active expert.
constexpr int tile_bound(int m,int e,int bm) {
    return m<=e ? m : e+(m-e)/bm;
}

struct segment { int expert,first,limit; };

// Each wave finds the owner of a compact tile ordinal. The six scan
// steps process 64 experts in parallel, including empty intervals.
template<int BM>
__device__ inline segment locate(problem p,int tile) {
    int lane=laneid(),end=p.offsets[p.e];
    if (p.offsets[0] || unsigned(end)>unsigned(p.m) || tile>=end) return {-1,0,0};
    for (int64_t base=0;base<p.e;base+=64) {
        int e=int(base)+lane;
        int lo=e<p.e ? p.offsets[e] : 0;
        int hi=e<p.e ? p.offsets[e+1] : 0;
        int count=lo>=0 && hi<=end && hi>lo ? 1+(hi-lo-1)/BM : 0;
        int sum=count;
#pragma unroll
        for (int j=1;j<64;j*=2) {
            int prev=__shfl_up(sum,j,64);
            if (lane>=j) sum+=prev;
        }
        auto mask=__ballot(sum>tile);
        if (mask) {
            int src=__ffsll(mask)-1;
            int start=__shfl(lo,src,64);
            int skip=__shfl(sum-count,src,64);
            return {int(base)+src,start+(tile-skip)*BM,__shfl(hi,src,64)};
        }
        tile-=__shfl(sum,63,64);
    }
    return {-1,0,0};
}

using pair=arch::byte_pair;
#ifdef KITTENS_GFX936
constexpr bool native=true;
#else
constexpr bool native=false;
#endif

template<class T,bool Aligned>
__device__ inline pair read(const void* base,size_t row,int k,int64_t col) {
    const auto* src=static_cast<const unsigned char*>(base)+row*k*sizeof(T);
    if constexpr (Aligned) {
        pair a;
        __builtin_memcpy(&a,__builtin_assume_aligned(src+col*sizeof(T),8),8);
        return a;
    } else {
        uint64_t x=0;
        const int width=8/sizeof(T);
#pragma unroll 1
        for (int j=0;j<width;++j) {
            using bits=std::conditional_t<sizeof(T)==1,uint8_t,uint16_t>;
            bits b;
            auto off=col+j<k ? col+j : 0;
            __builtin_memcpy(&b,src+off*sizeof(T),sizeof(T));
            x|=uint64_t(col+j<k ? b : 0)<<(j*8*sizeof(T));
        }
        return std::bit_cast<pair>(x);
    }
}

template<class T> using quad=std::conditional_t<std::is_same_v<T,int8>,arch::accum_quad,arch::f32x4>;

template<class T> __device__ inline quad<T> mmac(pair a,pair b,quad<T> x) {
    if constexpr (std::is_same_v<T,int8>) return arch::mmac_integer<int8>(a,b,x);
    else if constexpr (std::is_same_v<T,bf16>)
        return arch::mmac(std::bit_cast<arch::i16x4>(a),std::bit_cast<arch::i16x4>(b),x);
    else if constexpr (std::is_same_v<T,half>)
        return arch::mmac_f16(std::bit_cast<arch::f16x4>(a),std::bit_cast<arch::f16x4>(b),x);
#ifdef KITTENS_GFX938
    else return arch::mmac_fp8<T,T>(a,b,x);
#endif
}

template<class T,int I,int J,int P,bool Aligned>
struct panel {
    pair a[I],b[P][J];
    __device__ void fetch(problem p,segment s,int row,int col,int64_t k) {
        const int l=laneid()%16;
        k+=(laneid()/16)*(8/sizeof(T));
#pragma unroll
        for (int i=0;i<I;++i) {
            unsigned r=unsigned(row)+16*i+l;
            a[i]=read<T,Aligned>(p.a,min(r,unsigned(s.limit-1)),p.k,k);
        }
#pragma unroll
        for (int t=0;t<P;++t)
#pragma unroll
            for (int j=0;j<J;++j) {
                unsigned c=unsigned(col)+16*j+l;
                b[t][j]=read<T,Aligned>(p.w,(size_t(s.expert)*P+t)*p.n+min(c,unsigned(p.n-1)),p.k,k);
            }
        return;
    }
};

__device__ inline int dr(int v) { return native ? laneid()%16 : 4*(laneid()/16)+v; }
__device__ inline int dc(int v) { return native ? 4*v+laneid()/16 : laneid()%16; }

// A and both contiguous weight halves share the same K loop. The next
// fragment can be issued before the current dot products retire.
template<class T,int P,int I,int J,bool Pipeline,bool Aligned>
__device__ inline void compute(problem p,segment s,int row,int col) {
    constexpr int step=32/sizeof(T);
    constexpr bool quant=sizeof(T)==1;
    bool grouped=quant && (p.mode==scaling::block128 || p.mode==scaling::group128);
    // Keep the expert base out of the scalar address live set.
    asm volatile("" : "+v"(s.expert), "+v"(row), "+v"(col));
    arch::f32x4 sums[P][I][J]{};
    using panel_t=panel<T,I,J,P,Aligned>;
    panel_t current;
    for (int g=0;g<(grouped ? p.kg : 1);++g) {
        int64_t first=int64_t(g)*128,last=grouped && p.k-first>128 ? first+128 : p.k;
        quad<T> dot[P][I][J]{};
        if constexpr (Pipeline) current.fetch(p,s,row,col,first);
#pragma unroll 1
        for (int64_t k=first;k<last;k+=step) {
            panel_t next;
            if constexpr (Pipeline) {
                if (k+step<last) next.fetch(p,s,row,col,k+step);
            }
            else current.fetch(p,s,row,col,k);
            arch::schedule_boundary();
#pragma unroll
            for (int t=0;t<P;++t)
#pragma unroll
                for (int i=0;i<I;++i)
#pragma unroll
                    for (int j=0;j<J;++j) {
                        auto& d=dot[t][i][j];
                        d=mmac<T>(current.a[i],current.b[t][j],d);
                    }
            if constexpr (Pipeline) {
                if (k+step<last) current=next;
            }
        }
        if constexpr (quant) asm volatile("" : "+v"(s.expert));
#pragma unroll
        for (int i=0;i<I;++i)
#pragma unroll
            for (int v=0;v<4;++v) {
                unsigned r=min(unsigned(row)+16*i+dr(v),unsigned(s.limit-1));
                float a=1.f;
                if constexpr (quant) {
                    if (grouped) a=p.sa[p.column ? size_t(g)*p.m+r : size_t(r)*p.kg+g];
                    else if (p.mode==scaling::tensor) a=p.sa[0];
                    else a=p.sa[r];
                }
#pragma unroll
                for (int t=0;t<P;++t)
#pragma unroll
                    for (int j=0;j<J;++j) {
                        float x=float(dot[t][i][j][v]);
                        auto& z=sums[t][i][j];
                        if constexpr (quant) {
                            unsigned c=min(unsigned(col)+16*j+dc(v),unsigned(p.n-1));
                            size_t side=size_t(s.expert)*P+t;
                            float b=0.f;
                            if (grouped) {
                                size_t group=p.mode==scaling::block128 ? c/128 : c;
                                b=p.sw[(side*p.groups+group)*p.kg+g];
                                z[v]=__builtin_fmaf(x,a*b,z[v]);
                            } else {
                                if (p.mode==scaling::tensor) b=p.sw[p.shared_scale ? 0 : s.expert];
                                else b=p.sw[side*p.n+c];
                                z[v]=(x*a)*b;
                            }
                        } else z[v]=x;
                    }
            }
    }
#pragma unroll
    for (int i=0;i<I;++i)
#pragma unroll
        for (int j=0;j<J;++j)
#pragma unroll
            for (int v=0;v<4;++v) {
                unsigned r=unsigned(row)+16*i+dr(v),c=unsigned(col)+16*j+dc(v);
                if (r<unsigned(s.limit) && c<unsigned(p.n)) {
                    float x=sums[0][i][j][v];
                    if constexpr (P==2) x=silu(x)*sums[1][i][j][v];
                    size_t dst=size_t(r)*p.n+c;
                    if (p.fp16) static_cast<half*>(p.out)[dst]=cast<half>(x);
                    else static_cast<bf16*>(p.out)[dst]=cast<bf16>(x);
                }
            }
    return;
}

template<class T,bool Fused,int BM,int BN,int WM,int WN,bool Pipeline=true,bool Aligned=Pipeline>
__global__ __launch_bounds__(64*(BM/WM)*(BN/WN),1)
void product(problem p,int columns,int64_t tasks) {
    static_assert(BM%WM==0 && BN%WN==0 && WM%16==0 && WN%16==0);
    int wave=__builtin_amdgcn_readfirstlane(warpid());
    for (int64_t b=blockIdx.x;b<tasks;b+=gridDim.x) {
        auto s=locate<BM>(p,int(b/columns));
        if (s.expert<0) continue;
        int64_t row=int64_t(s.first)+wave/(BN/WN)*WM;
        int64_t col=b%columns*BN+wave%(BN/WN)*WN;
        if (row<s.limit && col<p.n)
            compute<T,Fused ? 2 : 1,WM/16,WN/16,Pipeline,Aligned>(p,s,int(row),int(col));
    }
    return;
}

template<class T,bool Fused,int BM,int BN,int WM,int WN,bool Pipeline=true,bool Aligned=Pipeline>
inline void submit(const problem& p,hipStream_t st,int cap=65535) {
    int columns=1+(p.n-1)/BN;
    int64_t tasks=int64_t(tile_bound(p.m,p.e,BM))*columns;
    int blocks=int(std::min<int64_t>(tasks,cap));
    product<T,Fused,BM,BN,WM,WN,Pipeline,Aligned><<<blocks,64*(BM/WM)*(BN/WN),0,st>>>(p,columns,tasks);
    HK_CHECK(hipGetLastError());
    return;
}

template<class T,bool Fused>
inline void dispatch(const problem& p,hipStream_t st) {
    if (p.k%(32/sizeof(T)) || ((uintptr_t(p.a)|uintptr_t(p.w))&7))
        submit<T,Fused,16,32,16,16,false>(p,st);
    else if (int64_t(p.m)<=int64_t(p.e)*16) {
        if constexpr (sizeof(T)==2) submit<T,Fused,16,32,16,32>(p,st);
        else submit<T,Fused,16,16,16,16>(p,st);
    } else if constexpr (sizeof(T)==2) {
        submit<T,Fused,64,128,32,64>(p,st);
    } else if constexpr (native) {
        // Limit the simultaneous scale and accumulator live ranges.
        if constexpr (Fused) submit<T,true,16,32,16,32>(p,st);
        else submit<T,false,64,64,32,32,false,true>(p,st);
    } else submit<T,Fused,32,64,32,32>(p,st);
    return;
}

inline problem prepare(storage a,storage w,storage offsets,storage y,bool gate,scales sc,
                       bool quant,bool fp8,bool fp16,hipStream_t st) {
    const int m=a.d[0],k=a.d[1],e=w.d[0],n=y.d[1],parts=gate?2:1;
    require(a.rank==2 && w.rank==3 && y.matches({m,n}) && n<=INT_MAX/parts &&
            w.matches({e,parts*n,k}) && e<INT_MAX && offsets.matches({e+1}),
            "expected A[M,K], W[E,N or 2*N,K], offsets[E+1], out[M,N]");
    auto x=sc.a.get(),z=sc.w.get();
    const int kg=1+(k-1)/128,groups=sc.mode==scaling::block128 ? 1+(n-1)/128 : n;
    if (!quant) require(sc.mode==scaling::none && !x.rank && !z.rank && !sc.column_a,
                        "half inputs do not take scales");
    else {
        require(!fp8 || sc.mode==scaling::block128,"FP8 requires B128 scaling");
        switch (sc.mode) {
        case scaling::tensor:
            require(!sc.column_a && x.matches({1}) && (z.matches({1}) || z.matches({e})),
                    "T expects scales [1] and [1] or [E]");
            break;
        case scaling::row:
            require(!sc.column_a && x.matches({m}) && z.matches({e,parts*n}),"R expects [M] and [E,P*N]");
            break;
        case scaling::block128:
        case scaling::group128:
            require((sc.column_a ? x.matches({kg,m}) : x.matches({m,kg})) &&
                    (z.matches({e,parts*groups,kg}) || (gate && z.matches({e,2,groups,kg}))),
                    "expected one activation scale per row and group, separate gate/up weight blocks");
            break;
        default: require(false,"missing or unsupported scale mode");
        }
    }
    check(st,{a,w,offsets,x,z},{y});
    return {a.ptr,w.ptr,y.ptr,static_cast<int*>(offsets.ptr),static_cast<float*>(x.ptr),
            static_cast<float*>(z.ptr),m,n,k,e,kg,groups,sc.mode,sc.column_a,z.matches({1}),fp16};
}

template<payload T,narrow D>
inline void launch_product(view<T> a,view<T> w,view<int> offsets,view<D> out,scales sc,
                           bool gate,hipStream_t st) {
    auto p=prepare(a.get(),w.get(),offsets.get(),out.get(),gate,sc,sizeof(T)==1,
                   sizeof(T)==1 && !std::is_same_v<T,int8>,std::is_same_v<D,half>,st);
    if (gate) dispatch<T,true>(p,st);
    else dispatch<T,false>(p,st);
    return;
}
} // namespace hk_moe::detail
