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

// A physical row is 64 bytes for both operand widths. The same XOR
// repeats every 16 rows, including at the boundary between weights.
using vector16=unsigned __attribute__((ext_vector_type(4)));
template<class T,int M,int N,int P,int WM,int WN,bool Grouped>
struct block {
    static constexpr int BK=64/sizeof(T),I=WM/16,J=WN/16;
    using stage=st<T,64,BK>;
    static constexpr int waves=M/WM*(N/WN),threads=waves*64;
    static constexpr int rows=M+N*P,packets=(rows*4+threads-1)/threads;
    static_assert(rows*16>=waves*WN*8);
    static_assert(N%WN==0 && M%WM==0 && (WN==16 || WN==32 || WN==64));
    static_assert(!Grouped || 128%N==0);
    struct alignas(16) shared {
        unsigned sm[rows*16];
        float cache[sizeof(T)==1 ? rows : 1];
        segment owner;
    };
    using dot_type=quad<T>[P][I][J];
    using sum_type=arch::f32x4[P][I][J];

    // Precompute each row pointer outside the pipeline. Padding reuses the
    // last live row, and no invalid row contributes to the masked epilogue.
    struct loader {
        // Small tiles schedule complete weight panels before the short A
        // panel. Rotate back to A, gate, up order when committing to LDS.
        __device__ static int panel_row(int r) {
            if constexpr (M<=32) return r>=P*N ? r-P*N : r+M;
            else return r;
        }
        const unsigned char* src[packets];
        vector16 data[packets];
        __device__ void init(problem p,segment s,int col) {
#pragma unroll
            for (int i=0;i<packets;++i) {
                int id=threadIdx.x+i*threads;
                if (id>=rows*4) continue;
                int r=panel_row(id/4);
                bool a=r<M;
                auto base=static_cast<const unsigned char*>(a ? p.a : p.w);
                int c=max(0,r-M);
                size_t w=(size_t(s.expert)*P+c/N)*p.n+min(unsigned(col)+unsigned(c%N),unsigned(p.n-1));
                size_t row=a ? min(unsigned(s.first)+r,unsigned(s.limit-1)) : w;
                src[i]=base+row*p.k*sizeof(T)+16*(id%4);
            }
            return;
        }
        __device__ void fetch(int step) {
#pragma unroll
            for (int i=0;i<packets;++i)
                if (threadIdx.x+i*threads<rows*4) __builtin_memcpy(&data[i],__builtin_assume_aligned(src[i]+size_t(step)*64,16),16);
            return;
        }
        __device__ void commit(shared& mem) {
#pragma unroll
            for (int i=0;i<packets;++i) {
                int t=threadIdx.x+i*threads;
                if (t>=rows*4) continue;
                t=panel_row(t/4)*4+t%4;
                int pos=stage::index(t*(16/sizeof(T)))*sizeof(T)/4;
                vector16 v=(pos&2) ? data[i].zwxy : data[i];
                __builtin_memcpy(__builtin_assume_aligned(mem.sm+(pos&~3),16),&v,16);
            }
            return;
        }
    };

    __device__ static pair get(const shared& mem,int r,int k) {
        int j=(r+laneid()%16)*BK+k*(BK/2)+(laneid()/16)*(BK/8);
        pair v;
        __builtin_memcpy(&v,__builtin_assume_aligned(mem.sm+stage::index(j)*sizeof(T)/4,8),8);
        return v;
    }
    __device__ static void multiply(const shared& mem,int mi,int ni,dot_type& dot,bool zero) {
#pragma unroll
        for (int k=0;k<2;++k) {
            pair a[I],b[P][J];
#pragma unroll
            for (int i=0;i<I;++i) a[i]=get(mem,mi+16*i,k);
#pragma unroll
            for (int t=0;t<P;++t)
#pragma unroll
                for (int j=0;j<J;++j) b[t][j]=get(mem,M+t*N+ni+16*j,k);
#pragma unroll
            for (int t=0;t<P;++t)
#pragma unroll
                for (int i=0;i<I;++i)
#pragma unroll
                    for (int j=0;j<J;++j) {
                        auto& d=dot[t][i][j];
                        d=mmac<T>(a[i],b[t][j],zero && !k ? quad<T>{} : d);
                    }
        }
        return;
    }

    __device__ static void scales_in(shared& mem,problem p,segment s,int col,int g) {
        // A fused tile can have more scale rows than threads.
#pragma unroll
        for (int base=0;base<rows;base+=threads) {
            int id=base+threadIdx.x;
            if (id<M) {
                unsigned r=min(unsigned(s.first)+id,unsigned(s.limit-1));
                size_t ai=p.column ? size_t(g)*p.m+r : size_t(r)*p.kg+g;
                if constexpr (!Grouped) ai=p.mode==scaling::row ? r : 0;
                mem.cache[id]=p.sa[ai];
            }
            if (id>=M && id<rows) {
                int u=id-M,t=u/N;
                size_t side=size_t(s.expert)*P+t;
                unsigned c=min(unsigned(col)+u%N,unsigned(p.n-1));
                if constexpr (Grouped) {
                    // One broadcast per weight block. Vector scales vary by column.
                    if (p.mode==scaling::group128 || u%N==0) {
                        size_t v=p.mode==scaling::group128 ? c : c/128;
                        mem.cache[id]=p.sw[(side*p.groups+v)*p.kg+g];
                    }
                } else {
                    size_t wi=p.mode==scaling::row ? side*p.n+c : (p.shared_scale ? 0 : s.expert);
                    mem.cache[id]=p.sw[wi];
                }
            }
        }
        return;
    }

    __device__ static void apply(const shared& mem,int mi,int ni,bool scalar,
                                  const dot_type& dot,sum_type& sums) {
        asm volatile("" : "+v"(mi), "+v"(ni));
#pragma unroll
        for (int t=0;t<P;++t)
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int v=0;v<4;++v) {
                    float b=mem.cache[M+N*t+(scalar ? 0 : ni+16*j+dc(v))];
#pragma unroll
                    for (int i=0;i<I;++i) {
                        auto& y=sums[t][i][j];
                        float a=mem.cache[mi+16*i+dr(v)];
                        float x=float(dot[t][i][j][v]);
                        if constexpr (Grouped) y[v]=__builtin_fmaf(x,a*b,y[v]);
                        else y[v]=(x*a)*b;
                    }
                }
        return;
    }

    __device__ static unsigned encode(float x,float y,bool fp16) {
        asm volatile("" : "+v"(x), "+v"(y));
        if (fp16) return arch::fp16_pair_bits(x,y);
#ifdef KITTENS_GFX936
        return unsigned(arch::bf16_bits(x))|(unsigned(arch::bf16_bits(y))<<16);
#else
        return arch::bf16_pair_bits(x,y);
#endif
    }

    // Recycle the operand panels as disjoint wave-local 16-row bands.
    // The two accumulator layouts need different row and word permutations.
    __device__ static int word(int r,int c) {
        if constexpr (WN==16) return (r*8+c)^(((r>>2)&1)*16);
        int x=c^(((r>>2)&1)*8);
        return WN==32 ? 16*r+x : 32*r+(x^((r&1)*16));
    }
    __device__ static void write(shared& mem,problem p,unsigned row,unsigned col,int end,
                                 const sum_type& sums) {
        unsigned* scratch=mem.sm+warpid()*WN*8;
        int id=laneid(),r=id%16,q=id/16;
#pragma unroll
        for (int i=0;i<I;++i) {
#pragma unroll
            for (int j=0;j<J;++j) {
                auto x=sums[0][i][j];
                if constexpr (P==2) {
#pragma unroll
                    for (int v=0;v<4;++v) x[v]=silu(x[v])*sums[1][i][j][v];
                }
#pragma unroll
                for (int l=0;l<2;++l) {
                    unsigned u=encode(x[2*l],x[2*l+1],p.fp16);
                    if constexpr (native) scratch[128*j+64*l+16*(q^l)+r]=u;
                    else {
                        unsigned other=arch::swap_neighbor_lanes(u);
                        unsigned pack=(r&1) ? ((u&0xffff0000u)|(other>>16)) : ((u&65535u)|(other<<16));
                        scratch[word(4*q+2*l+(r&1),8*j+r/2)]=pack;
                    }
                }
            }
            arch::wait_lds();
#pragma unroll
            for (int h=0;h<(WN+31)/32;++h) {
                if constexpr (WN==16) if (id>=32) continue;
                unsigned a,b,words[4];
                if constexpr (native) {
                    int j=2*h+q/2,l=q%2;
                    unsigned u[4];
#pragma unroll
                    for (int k=0;k<4;++k) u[k]=scratch[128*j+64*l+16*(k^l)+r];
#pragma unroll
                    for (int k=0;k<2;++k) {
                        words[k]=(u[2*k]&65535u)|(u[2*k+1]<<16);
                        words[k+2]=(u[2*k]>>16)|(u[2*k+1]&0xffff0000u);
                    }
                    a=row+16*i+r;
                    b=col+16*j+8*l;
                } else {
                    int y=id/(WN/8)+h*8,c=id%(WN/8)*8;
                    __builtin_memcpy(words,__builtin_assume_aligned(scratch+word(y,c/2),16),16);
                    a=row+16*i+y;
                    b=col+c;
                }
                if (a<unsigned(end) && b<unsigned(p.n)) {
                    auto dst=static_cast<unsigned char*>(p.out)+(size_t(a)*p.n+b)*2;
                    __builtin_memcpy(__builtin_assume_aligned(dst,16),words,16);
                }
            }
            if (i+1<I) arch::wait_lds();
        }
        return;
    }
};

template<class T,class B,bool Pipeline,int M,int N,int P,int WM,int WN,bool Grouped>
__global__ __launch_bounds__(B::threads,1)
void cooperative(problem p,int columns,int64_t tasks) {
    __shared__ typename B::shared mem;
    int wave=warpid(),mi=wave/(N/WN)*WM,ni=wave%(N/WN)*WN;
    int steps=p.k/B::BK;
    for (int64_t task=blockIdx.x;task<tasks;task+=gridDim.x) {
        if (!wave) {
            auto tile=locate<M>(p,int(task/columns));
            if (!laneid()) mem.owner=tile;
        }
        __syncthreads();
        segment s{__builtin_amdgcn_readfirstlane(mem.owner.expert),
                  __builtin_amdgcn_readfirstlane(mem.owner.first),
                  __builtin_amdgcn_readfirstlane(mem.owner.limit)};
        // The compact row ordinal grows monotonically across grid strides.
        if (s.expert<0) break;
        int col=int(task%columns)*N;
        // Keep small-tile address arithmetic out of the scalar register file.
        if constexpr (M<=32)
            asm volatile("" : "+v"(col), "+v"(s.expert), "+v"(s.first), "+v"(s.limit));
        typename B::loader next;
        next.init(p,s,col);
        if constexpr (Pipeline) next.fetch(0);
        typename B::dot_type dot{};
        typename B::sum_type sums{};
#pragma unroll 1
        for (int step=0;step<steps;++step) {
            if constexpr (!Pipeline) next.fetch(step);
            if constexpr (sizeof(T)==1) {
                if (Grouped ? !(step&1) : step==0)
                    B::scales_in(mem,p,s,col,step/2);
            }
            next.commit(mem);
            __syncthreads();
            if constexpr (Pipeline) {
                if (step+1<steps) next.fetch(step+1);
            }
            arch::schedule_boundary();
            B::multiply(mem,mi,ni,dot,Grouped && !(step&1));
            if constexpr (Grouped) {
                if ((step&1) || step+1==steps)
                    B::apply(mem,mi,ni,p.mode==scaling::block128,dot,sums);
            }
            arch::schedule_boundary();
            __syncthreads();
        }
        if constexpr (sizeof(T)==1 && !Grouped) B::apply(mem,mi,ni,false,dot,sums);
        if constexpr (sizeof(T)==1)
            B::write(mem,p,unsigned(s.first)+mi,unsigned(col)+ni,s.limit,sums);
        else B::write(mem,p,unsigned(s.first)+mi,unsigned(col)+ni,s.limit,dot);
        // A second grid-stride iteration must not race the ownership broadcast.
        if (task+gridDim.x<tasks) __syncthreads();
    }
    return;
}

template<class T,int P,int M,int N,int WM,int WN,bool Grouped,bool Pipeline=true>
inline void collaborate(problem p,hipStream_t stream) {
    using B=block<T,M,N,P,WM,WN,Grouped>;
    int columns=1+(p.n-1)/N;
    int64_t tasks=int64_t(tile_bound(p.m,p.e,M))*columns;
    int grid_size=int(std::min<int64_t>(tasks,65535));
    cooperative<T,B,Pipeline,M,N,P,WM,WN,Grouped><<<grid_size,B::threads,0,stream>>>(p,columns,tasks);
    HK_CHECK(hipGetLastError());
    return;
}

template<class T,int P,bool Grouped>
inline void choose_block(problem p,launch_context ctx) {
    constexpr int N=sizeof(T)==1 || P==2 ? 64 : 128;
    constexpr int M=sizeof(T)==1 && P==2 ? 64 : 128;
    int64_t tiles=int64_t(tile_bound(p.m,p.e,M))*((p.n-1)/N+1);
    int device=ctx.managed_device;
    if (device<0) HK_CHECK(hipGetDevice(&device));
    if (p.k>512/int(sizeof(T)) && p.m<=int64_t(p.e)*48) {
        if (p.m<=int64_t(p.e)*16) {
            // Split narrow half grids across more CTAs. For byte inputs
            // two scaled accumulators share one wave's register budget.
            if constexpr (sizeof(T)==2) {
                if (int64_t(tile_bound(p.m,p.e,16))*((p.n-1)/128+1)<units(device))
                    collaborate<T,P,16,32,16,16,Grouped>(p,ctx.stream);
                else collaborate<T,P,16,128,16,32,Grouped>(p,ctx.stream);
            } else collaborate<T,P,16,128,16,P==2 ? 16 : 32,Grouped>(p,ctx.stream);
        } else if constexpr (sizeof(T)==1 && P==2)
            collaborate<T,P,32,64,16,16,Grouped>(p,ctx.stream);
        else collaborate<T,P,32,128,16,32,Grouped>(p,ctx.stream);
    } else if constexpr (M==64) {
        // The two byte products already use 16x32 per wave. Taking the
        // full eight waves keeps the loader and scale-address state small.
        collaborate<T,P,M,N,M/4,N/2,Grouped>(p,ctx.stream);
    } else if (tiles>=units(device) && int64_t(p.m)>=int64_t(p.e)*96)
        collaborate<T,P,M,N,M/4,N/2,Grouped>(p,ctx.stream);
    else collaborate<T,P,M/2,N,M/4,N/2,Grouped>(p,ctx.stream);
    return;
}

template<class T,bool Fused>
inline void dispatch(const problem& p,launch_context ctx) {
    auto st=ctx.stream;
    bool shared=p.k%(64/sizeof(T))==0 && p.n%8==0 &&
                !((uintptr_t(p.a)|uintptr_t(p.w)|uintptr_t(p.out))&15);
    if (p.k%(32/sizeof(T)) || ((uintptr_t(p.a)|uintptr_t(p.w))&7))
        submit<T,Fused,16,32,16,16,false>(p,st);
    else if (p.m<=int64_t(p.e)*16 && (!shared || p.k<=512/int(sizeof(T)))) {
        if constexpr (sizeof(T)==2) submit<T,Fused,16,32,16,32>(p,st);
        else submit<T,Fused,16,16,16,16>(p,st);
    } else if (!shared) {
        submit<T,Fused,16,32,16,32>(p,st);
    } else {
        constexpr int P=Fused ? 2 : 1;
        if constexpr (sizeof(T)==2) choose_block<T,P,false>(p,ctx);
        else if constexpr (std::is_same_v<T,int8>) {
            if (p.mode==scaling::block128 || p.mode==scaling::group128) choose_block<T,P,true>(p,ctx);
            else choose_block<T,P,false>(p,ctx);
        } else choose_block<T,P,true>(p,ctx);
    }
    return;
}

inline problem prepare(storage a,storage w,storage offsets,storage y,bool gate,scales sc,
                       bool quant,bool fp8,bool fp16,launch_context ctx) {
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
    ctx.validate({a,w,offsets,x,z},{y});
    return {a.ptr,w.ptr,y.ptr,static_cast<int*>(offsets.ptr),static_cast<float*>(x.ptr),
            static_cast<float*>(z.ptr),m,n,k,e,kg,groups,sc.mode,sc.column_a,z.matches({1}),fp16};
}

template<payload T,narrow D>
inline void launch_product(view<T> a,view<T> w,view<int> offsets,view<D> out,scales sc,
                           bool gate,launch_context ctx) {
    auto p=prepare(a.get(),w.get(),offsets.get(),out.get(),gate,sc,sizeof(T)==1,
                   sizeof(T)==1 && !std::is_same_v<T,int8>,std::is_same_v<D,half>,ctx);
    if (gate) dispatch<T,true>(p,ctx);
    else dispatch<T,false>(p,ctx);
    return;
}
} // namespace hk_moe::detail
