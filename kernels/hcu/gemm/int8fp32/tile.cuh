// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"
#include "../shared/block.cuh"
#include "../shared/workspace.cuh"
#include <algorithm>

namespace hk_int8::detail {
inline hk_gemm::detail::Slot split_pool[16][4];
using Lease = hk_gemm::detail::PoolLease<split_pool>;
using accum_layout = kittens::detail::acc_layout;
constexpr bool native = std::is_same_v<accum_layout,kittens::detail::mmac_native_l>;
template<class T> using panel = st<T,64,64>;
using packet = unsigned __attribute__((ext_vector_type(4)));

// Four threads cover a row. Even a shifted INT8 base is naturally aligned
// for this byte copy. Only a partial last packet needs individual bounds.
template<integer_byte T, int Rows, int Threads, bool Tail>
struct transfer {
    static constexpr int count = Rows*4/Threads;
    packet data[count];

    __device__ void fetch(matrix<T> x, int row, int k) {
#pragma unroll
        for (int i=0; i<count; ++i) {
            const int t = i*Threads+threadIdx.x;
            const int u = row+t/4, col = k+16*(t%4);
            if constexpr (Tail) {
                if (u>=x.rows() || col>x.cols()-16) {
                    packet v{};
#pragma unroll
                    for (int j=0; j<16; ++j)
                        if (u<x.rows() && col+j<x.cols())
                            v[j/4] |= unsigned(uint8_t(x[{u,col+j}]))<<(8*(j%4));
                    data[i]=v;
                    continue;
                }
            }
            __builtin_memcpy(&data[i],&x[{u,col}],16);
        }
        return;
    }

    __device__ void commit(panel<T>* dst) const {
#pragma unroll
        for (int i=0; i<count; ++i) {
            const int j = (i*Threads+threadIdx.x)*16;
            const int pos = panel<T>::index(j%4096);
            // The panel XOR can exchange the two 8-byte halves.
            packet v = (pos&8) ? data[i].zwxy : data[i];
            __builtin_memcpy(__builtin_assume_aligned(dst[j/4096].data+(pos&~15),16),&v,16);
        }
        return;
    }
};

template<int R, class T>
__device__ inline void read(rt<T,R,32>& dst, const panel<T>* panels, int row, int k) {
#pragma unroll
    for (int i=0; i<R/16; ++i) {
        const int u = row+16*i+laneid()%16;
        const int j = panel<T>::index((u%64)*64+k+8*(laneid()/16));
        __builtin_memcpy(dst.tiles[i][0].data,
                         __builtin_assume_aligned(panels[u/64].data+j,8),8);
    }
    return;
}

template<class D>
__device__ inline D narrow(float x) {
    // Finish the second FP32 multiply before conversion, including on
    // the scalar path where DTK could otherwise select fma_mixlo_f16.
    if constexpr (std::is_same_v<D,half>) asm("" : "+v"(x));
    return base_types::convertor<D,float>::convert(x);
}

enum class mode { tensor, row, block, column_a, vectors, dynamic };
struct scales {
    const float *a, *b;
    mode kind;
    int kg;
};

// A lane owns four adjacent rows on the column layout and four
// interleaved columns on the native layout. Never permute a partial sum.
__device__ inline int row_offset(int s) {
    return native ? laneid()%16 : 4*(laneid()/16)+s;
}
__device__ inline int col_offset(int s) {
    return native ? 4*s+laneid()/16 : laneid()%16;
}

#ifdef KITTENS_GFX936
// For a fixed slot s, lane 16*q+r owns (r,4*s+q). XOR the half-vector
// into the quadrant so both read and write phases use distinct banks.
template<int R,int W,class T,class L,class Space>
__device__ inline void native_store(matrix<T> out,const rt_fl<R,W,L>& z,int row,int col,Space& buf) {
    __syncthreads();
    auto* mem=reinterpret_cast<uint32_t*>(&buf)+warpid()*512;
    int r=laneid()%16,q=laneid()/16;
#pragma unroll
    for (int i=0;i<R/16;i++) {
#pragma unroll
        for (int j=0;j<W/16;j++)
#pragma unroll
            for (int l=0;l<2;l++) {
                const auto& x=z.tiles[i][j];
                mem[128*j+64*l+16*(q^l)+r]=uint32_t(std::bit_cast<uint16_t>(narrow<T>(x.slot(2*l)))) |
                    (uint32_t(std::bit_cast<uint16_t>(narrow<T>(x.slot(2*l+1))))<<16);
            }
        arch::wait_lds();
#pragma unroll
        for (int t=0;t<W/32;t++) {
            int j=2*t+q/2,l=q%2;
            uint32_t a[4],v[4];
#pragma unroll
            for (int k=0;k<4;k++) a[k]=mem[128*j+64*l+16*(k^l)+r];
#pragma unroll
            for (int k=0;k<2;k++) {
                v[k]=(a[2*k]&65535u)|(a[2*k+1]<<16);
                v[k+2]=(a[2*k]>>16)|(a[2*k+1]&0xffff0000u);
            }
            __builtin_memcpy(__builtin_assume_aligned(&out[{row+16*i+r,col+16*j+8*l}],16),v,16);
        }
        if (i+1<R/16) arch::wait_lds();
    }
    return;
}
#endif

// Reuse a 16x32 band per wave. On the native layout, XOR the row
// quadrant into the high bank bit. On col_l, read each four-lane pack
// as a vector. Both paths emit naturally aligned 16-byte global stores.
template<class D,int R,int C,class L,class Space>
__device__ inline void store32(matrix<D> out, const rt<D,R,C,L>& z, int row, int col, Space& sm) {
    static_assert(sizeof(D)==4 && sizeof(Space)>=8*512*sizeof(uint32_t));
    __syncthreads();
    auto* mem=reinterpret_cast<uint32_t*>(&sm)+warpid()*512;
    const int r=laneid()%16, q=laneid()/16;
#pragma unroll
    for (int i=0;i<R/16;++i)
#pragma unroll
        for (int j=0;j<C/16;j+=2) {
#pragma unroll
            for (int p=0;p<2;++p)
#pragma unroll
                for (int s=0;s<4;++s) {
                    const int bank=16*(native ? q^s : q)+r;
                    mem[256*p+64*s+bank]=std::bit_cast<uint32_t>(z.tiles[i][j+p].slot(s));
                }
            arch::wait_lds();
#pragma unroll
            for (int p=0;p<2;++p) {
                packet v;
                if constexpr (native) {
#pragma unroll
                    for (int l=0;l<4;++l) v[l]=mem[256*p+64*q+16*(l^q)+r];
                } else {
                    __builtin_memcpy(&v,__builtin_assume_aligned(mem+256*p+laneid()*4,16),16);
                }
                const int u=native ? r : 4*(r/4)+q, c=native ? 4*q : 4*(r%4);
                auto* dst=&out[{row+16*i+u,col+16*(j+p)+c}];
                __builtin_memcpy(__builtin_assume_aligned(dst,16),&v,16);
            }
            if (i+1<R/16 || j+2<C/16) arch::wait_lds();
        }
    return;
}

template<int M, int N, int BK, bool Grouped, bool Tail=false, bool Split=false,
         bool Packed=false, int GridGroup=1, int Blocks=1,
         mode Mode=mode::dynamic, bool Coop=false, class D,
         int Threads=(M==64 ? 256 : 512)>
__global__ __launch_bounds__(Threads,Blocks)
void multiply(matrix<int8> a, matrix<int8> bt, matrix<D> out, scales sc,
              arch::f32x4* partial, int splits) {
    constexpr int R=(M==256 || N==256) ? 64 : 32, C=N>=128 ? 64 : 32, panels=BK/64;
    constexpr bool raw=std::is_same_v<D,int32>;
    static_assert(!Split || (M==64 && N==64 && BK==128 && !Tail));
    static_assert(!Packed || (!Tail && !Split && M>=128));
    static_assert(!Grouped || !raw);
    struct storage {
        panel<int8> as[panels][M/64];
        panel<int8> bs[panels][N/64];
    };
    __shared__ storage sm;
    __shared__ float cache[M+(Mode==mode::block ? 0 : N)];
    static_assert(!Coop || Grouped);
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    const int tm=1+(m-1)/M, tn=1+(n-1)/N;
    int t=blockIdx.x, start=0, end=k;
    if constexpr (Split) {
        const int part=t/(tm*tn);
        t%=tm*tn;
        start=int(int64_t(k/128)*part/splits)*128;
        end=int(int64_t(k/128)*(part+1)/splits)*128;
    }
    auto [x,y]=hk_gemm::raster<GridGroup>(t,tm,tn);
    const int warp=M==64 ? __builtin_amdgcn_readfirstlane(warpid()) : warpid();
    const int mi=warp/(N/C)*R, ni=warp%(N/C)*C;
    const int row=x*M+mi, col=y*N+ni;
    rt_int32<R,C,accum_layout> dot{};
    rt_fl<R,C,accum_layout> sum{};
    transfer<int8,M,Threads,Tail> next_a[panels];
    transfer<int8,N,Threads,Tail> next_b[panels];
    auto prefetch=[&](int j) {
#pragma unroll
        for (int p=0; p<panels; ++p) {
            next_a[p].fetch(a,x*M,j+64*p);
            next_b[p].fetch(bt,y*N,j+64*p);
        }
        return;
    };
    auto commit=[&](int step) {
        // One cooperative read of each row/column per block and K group.
        // The panel barriers already protect these factors across iterations.
        if constexpr (Coop) {
            if (BK==128 || step%2==0) {
                int g=start/128+step/(128/BK);
                const auto kind=Mode==mode::dynamic ? sc.kind : Mode;
                const int id=threadIdx.x;
                if (id<M) {
                    const int r=x*M+id;
                    const int64_t idx=kind==mode::column_a ? int64_t(g)*m+r : int64_t(r)*sc.kg+g;
                    cache[id]=(!Tail || r<m) ? sc.a[idx] : 0.f;
                }
                if (kind==mode::vectors && id>=M && id<M+N) {
                    const int c=y*N+(id-M);
                    cache[id]=(!Tail || c<n) ? sc.b[int64_t(c)*sc.kg+g] : 0.f;
                }
            }
        }
#pragma unroll
        for (int p=0; p<panels; ++p) {
            next_a[p].commit(sm.as[p]);
            next_b[p].commit(sm.bs[p]);
        }
        return;
    };
    const int steps=1+(end-start-1)/BK;
    auto merge=[&](int g) {
        int lane=laneid();
        asm volatile("" : "+v"(lane));
        const auto kind=Mode==mode::dynamic ? sc.kind : Mode;
        constexpr int nr=native ? R/16 : R/4, nc=native ? C/4 : C/16;
        float sa[nr], sb[nc];
        // Each wave lies inside one weight block. Only G128 varies by column.
#pragma unroll
        for (int i=0; i<nr; ++i) {
            int u=native ? 16*i+lane%16 : 16*(i/4)+4*(lane/16)+i%4;
            int r=row+u;
            if constexpr (Coop) sa[i]=cache[mi+u];
            else {
                int64_t ai=kind==mode::column_a ? int64_t(g)*m+r : int64_t(r)*sc.kg+g;
                sa[i]=(!Tail || r<m) ? sc.a[ai] : 0.f;
            }
        }
        if constexpr (Coop && native && Mode==mode::vectors) {
            // Four columns per lane per 16-column tile. Consume one strip
            // at a time so its factors die before the next four reads.
#pragma unroll
            for (int j=0;j<C/16;++j) {
                int base=ni+16*j+lane/16;
                asm volatile("" : "+v"(base));
                float weights[4];
#pragma unroll
                for (int s=0;s<4;++s) weights[s]=cache[M+base+4*s];
#pragma unroll
                for (int i=0;i<R/16;++i) {
                    auto& d=sum.tiles[i][j];
#pragma unroll
                    for (int s=0;s<4;++s)
                        d.slot(s)=__builtin_fmaf(float(dot.tiles[i][j].slot(s)),sa[i]*weights[s],d.slot(s));
                    asm volatile("" :: "v"(d.slot(0)),"v"(d.slot(1)),"v"(d.slot(2)),"v"(d.slot(3)));
                    arch::schedule_boundary();
                }
            }
        } else {
            if (kind==mode::vectors) {
#pragma unroll
                for (int j=0;j<nc;++j) {
                    int v=native ? 16*(j/4)+4*(j%4)+lane/16 : 16*j+lane%16;
                    int c=col+v;
                    if constexpr (Coop) sb[j]=cache[M+ni+v];
                    else sb[j]=(!Tail || c<n) ? sc.b[int64_t(c)*sc.kg+g] : 0.f;
                }
            } else sb[0]=sc.b[int64_t(col/128)*sc.kg+g];
#pragma unroll
            for (int i=0; i<R/16; ++i)
#pragma unroll
                for (int j=0; j<C/16; ++j)
#pragma unroll
                    for (int s=0; s<4; ++s) {
                        auto& dst=sum.tiles[i][j].slot(s);
                        const float a0=sa[native ? i : i*4+s];
                        const float b0=kind==mode::vectors ? sb[native ? 4*j+s : j] : sb[0];
                        dst=__builtin_fmaf(float(dot.tiles[i][j].slot(s)),a0*b0,dst);
                    }
        }
        return;
    };
    auto consume=[&](int step) {
#pragma unroll
        for (int j=0; j<BK; j+=32) {
            rt_int8<R,32> av;
            rt_int8<C,32> bv;
            read(av,sm.as[j/64],mi,j%64);
            read(bv,sm.bs[j/64],ni,j%64);
            if (Grouped && j==0 && (BK==128 || step%2==0)) {
                rt_int32<R,C,accum_layout> zero{};
                kittens::detail::integer_accumulate(dot,av,bv,zero);
            } else kittens::detail::integer_accumulate(dot,av,bv,dot);
        }
        if constexpr (Grouped) {
            if (BK==128 || step%2==1 || step+1==steps)
                merge(start/128+step/(128/BK));
        }
        return;
    };
    prefetch(start);
    commit(0);
    __syncthreads();
#pragma unroll 1
    for (int step=1; step<steps; ++step) {
        prefetch(start+step*BK);
        arch::schedule_boundary();
        consume(step-1);
        arch::schedule_boundary();
        __syncthreads();
        commit(step);
        __syncthreads();
    }
    consume(steps-1);
    if constexpr (Split) {
#pragma unroll
        for (int i=0; i<4; ++i) {
            const int pos=(blockIdx.x*4+i)*256+threadIdx.x;
            if constexpr (Grouped)
                partial[pos]=std::bit_cast<arch::f32x4>(sum.tiles[i/2][i%2].data);
            else partial[pos]=std::bit_cast<arch::f32x4>(dot.tiles[i/2][i%2].data);
        }
        return;
    }
#pragma unroll
    for (int i=0; i<R/16; ++i)
#pragma unroll
        for (int j=0; j<C/16; ++j)
#pragma unroll
            for (int s=0; s<4; ++s) {
                int r=row+16*i+row_offset(s), c=col+16*j+col_offset(s);
                if (Tail && (r>=m || c>=n)) continue;
                int v=dot.tiles[i][j].slot(s);
                if constexpr (raw) {
                    if constexpr (!Packed) out[{r,c}]=v;
                }
                else {
                    auto& f=sum.tiles[i][j].slot(s);
                    if constexpr (!Grouped)
                        f=(float(v)*sc.a[sc.kind==mode::row ? r : 0])*sc.b[sc.kind==mode::row ? c : 0];
                    if constexpr (!Packed) out[{r,c}]=narrow<D>(f);
                }
            }
    if constexpr (Packed && raw) store32(out,dot,row,col,sm);
    else if constexpr (Packed && sizeof(D)==4) store32(out,sum,row,col,sm);
    else if constexpr (Packed) {
#ifdef KITTENS_GFX936
        native_store(out,sum,row,col,sm);
#else
        hk_gemm::detail::lds_pk(out,sum,{row/R,col/C},sm);
#endif
    }
    return;
}

template<bool Grouped, class D>
__global__ void reduce(matrix<D> out, scales sc, const arch::f32x4* partial, int splits) {
    const int t=blockIdx.x, tn=out.cols()/64;
    const int row=64*(t/tn)+32*(warpid()/2);
    const int col=64*(t%tn)+32*(warpid()%2);
    using words=unsigned __attribute__((ext_vector_type(4)));
    using vec=std::conditional_t<Grouped,arch::f32x4,words>;
    vec sum[4]{};
    // Unsigned addition gives defined modulo 2^32 behavior for integer partials.
    for (int s=0; s<splits; ++s)
#pragma unroll
        for (int j=0; j<4; ++j)
            sum[j]+=std::bit_cast<vec>(partial[((s*gridDim.x+t)*4+j)*256+threadIdx.x]);
#pragma unroll
    for (int j=0; j<4; ++j)
#pragma unroll
        for (int i=0; i<4; ++i) {
            const int r=row+16*(j/2)+row_offset(i), c=col+16*(j%2)+col_offset(i);
            if constexpr (Grouped) out[{r,c}]=narrow<D>(sum[j][i]);
            else {
                int v=std::bit_cast<int>(sum[j][i]);
                if constexpr (std::is_same_v<D,int32>) out[{r,c}]=v;
                else out[{r,c}]=narrow<D>((float(v)*sc.a[sc.kind==mode::row ? r : 0])*
                                          sc.b[sc.kind==mode::row ? c : 0]);
            }
        }
    return;
}
} // namespace hk_int8::detail
