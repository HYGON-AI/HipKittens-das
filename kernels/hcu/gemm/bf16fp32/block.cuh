// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <climits>

namespace hk_gemm {
using namespace kittens;
using matrix = gl<bf16,-1,-1,-1,-1>;

namespace detail {
using panel = st_bf<64,32>;
using team = group<4>;

// Each four-wave team fills one 64x32 panel at a time. A four-wave
// block fills two panels for a long operand. With eight waves, team 1
// participates only for a long operand. All waves reach both barriers.
template<int Rows, int Waves, bool Vector>
struct operand {
    static constexpr int panels = Rows/64;
    static constexpr int teams = Waves/4;
    static constexpr int batches = (panels+teams-1)/teams;
    team::transfer<64,32,Vector> data[batches];

    __device__ void prefetch(matrix src, int block, int col) {
        const int id = threadIdx.x / team::GROUP_THREADS;
#pragma unroll
        for (int i=0; i<batches; ++i) {
            int part = i*teams+id;
            if (panels < teams && part >= panels) continue;
            const int lane = threadIdx.x % team::GROUP_THREADS;
            const int row = block*Rows+part*64;
            if constexpr (Vector) {
                data[i].prefetch(src,{row,col},lane);
            } else {
                // Factor the uniform row stride out of the per-lane address.
                const bf16* base = &src[{row+lane/32,col+lane%32}];
#pragma unroll
                for (int j=0; j<8; ++j)
                    data[i].values[j] = base[size_t(j)*8*src.cols()];
            }
        }
        return;
    }

    __device__ void commit(panel (&dst)[panels]) const {
        const int id = threadIdx.x / team::GROUP_THREADS;
#pragma unroll
        for (int i=0; i<batches; ++i) {
            int part = i*teams+id;
            if (panels >= teams || part < panels)
                data[i].commit(dst[part],threadIdx.x % team::GROUP_THREADS);
        }
        return;
    }
};

// Specialize by K tile so DTK inlines the two pipelines independently.
// Sharing this instantiation changes the BK32 fallback's address arithmetic.
template<int R, int BK=32>
__device__ inline void fragment(rt_bf<R,32>& dst, const panel* src, int wave) {
    constexpr int per_panel = 64/R;
    load(dst,subtile_inplace<R,32>(src[wave/per_panel],{wave%per_panel,0}));
    return;
}

// The panel XOR uses row bits 3:1, so the same offset repeats every 16 rows.
__device__ inline void read16(rt_bf<64,16>& dst, const panel& src, int half) {
    static_assert(panel::rows == 64 && panel::cols == 32 && panel::index(512) == 512);
    const int j = (laneid()%16)*32+half*16+(laneid()/16)*4;
    const int start = panel::index(j);
#pragma unroll
    for (int i=0; i<4; ++i)
        __builtin_memcpy(dst.tiles[i][0].data,
                         __builtin_assume_aligned(src.data+start+i*512,8),8);
    return;
}

// Four threads fetch one K32 row. The host bounds the element offsets.
template<int Rows>
__device__ inline void fetch_256x128(operand<Rows,8,true>& op, matrix src, int block, int k) {
    static_assert(Rows==256 || Rows==128);
    const int id = threadIdx.x, j = (id%4)*8;
#pragma unroll
    for (int b=0; b<Rows/128; ++b) {
        const int row = block*Rows+b*128+id/4;
        const int pos = row*src.cols()+j+k;
        __builtin_memcpy(op.data[b].values,__builtin_assume_aligned(src.raw_ptr+pos,16),16);
    }
    return;
}

#ifdef KITTENS_GFX938
// Adjacent slots hold two rows of the same column. Keep the original stores.
__device__ inline void direct_pk(matrix out, const rt_fl<32,32,col_l>& acc,
                                 coord<rt_fl<32,32,col_l>> index) {
    const auto p = index.unit_coord();
    const int row = p.r+4*(laneid()/16), col = p.c+laneid()%16;
#pragma unroll
    for (int i=0; i<2; ++i)
#pragma unroll
        for (int j=0; j<2; ++j) {
            const auto& f = acc.tiles[i][j];
#pragma unroll
            for (int s=0; s<4; s+=2) {
                const uint32_t u = arch::bf16_pair_bits(f.slot(s),f.slot(s+1));
                const uint16_t lo = uint16_t(u), hi = uint16_t(u>>16);
                const int r = row+16*i+s, c = col+16*j;
                __builtin_memcpy(&out[{r,c}],&lo,2);
                __builtin_memcpy(&out[{r+1,c}],&hi,2);
            }
        }
    return;
}

// XOR the row into the bank selection, preserving each four-word vector.
__device__ inline int index32(int r, int word) {
    return 32*r+(word ^ (((r>>2)&1)*8) ^ ((r&1)*16));
}

template<int R, class A>
__device__ inline void lds_pk(matrix out, const rt_fl<R,64,col_l>& acc,
                              coord<rt_fl<R,64,col_l>> index, A& as) {
    static_assert(sizeof(A)>=8*2048);
    __syncthreads(); // Retire all operand reads before reusing the A panels.
    // Each wave owns one 16x64 BF16 band. Only intra-wave waits remain.
    auto* scratch = reinterpret_cast<uint32_t*>(&as)+warpid()*512;
    const auto base = index.unit_coord();
    const int id = laneid(), q = id/16, c = id%16;
#pragma unroll
    for (int i=0; i<R/16; ++i) {
        uint32_t pairs[4][2];
#pragma unroll
        for (int j=0; j<4; ++j) {
            const auto& f = acc.tiles[i][j];
#pragma unroll
            for (int s=0; s<2; ++s)
                pairs[j][s] = arch::bf16_pair_bits(f.slot(2*s),f.slot(2*s+1));
        }
        arch::schedule_boundary(); // Encode the band before the first DPP.
#pragma unroll
        for (int j=0; j<4; ++j)
#pragma unroll
            for (int s=0; s<2; ++s) {
                // Even and odd lanes each assemble two columns of their own row.
                const uint32_t u = pairs[j][s], v = arch::swap_neighbor_lanes(u);
                const uint32_t own = (c&1) ? (u&0xffff0000u) : (u&0xffffu);
                const uint32_t pair = own | ((c&1) ? (v>>16) : (v<<16));
                const int r = 4*q+2*s+(c&1);
                __builtin_memcpy(scratch+index32(r,8*j+c/2),&pair,4);
            }
        arch::wait_lds();
#pragma unroll
        for (int part=0; part<2; ++part) {
            const int r = id/8+part*8, col = id%8*8;
            uint32_t vals[4];
            __builtin_memcpy(vals,__builtin_assume_aligned(scratch+index32(r,col/2),16),16);
            auto* ptr = &out[{base.r+16*i+r,base.c+col}];
            __builtin_memcpy(__builtin_assume_aligned(ptr,16),vals,16);
        }
        if (i+1<R/16) arch::wait_lds(); // Retire reads before the next band.
    }
    return;
}
#endif
} // namespace detail

struct block_coord { int m, n; };

// Each consecutive group of M rows visits one column at a time.
// The last group uses its actual height for both quotient and remainder.
template<int Group>
__host__ __device__ inline block_coord raster(int pid, int grid_m, int grid_n) {
    static_assert(Group==1 || Group==2 || Group==4 || Group==8);
    if constexpr (Group==1) return {pid/grid_n,pid%grid_n};
    const int first = pid/(Group*grid_n)*Group;
    const int height = grid_m-first < Group ? grid_m-first : Group;
    const int local = pid-first*grid_n;
    return {first+local%height,local/height};
}

#ifdef KITTENS_GFX938
template<int BM, int BN, int Waves, int Group, bool VA, bool VB, bool VectorOut = false>
#else
template<int BM, int BN, int Waves, int Group, bool VA, bool VB>
#endif
__global__ __launch_bounds__(Waves*64) void gemm_large(matrix a, matrix bt, matrix out) {
    static_assert((BM==64 || BM==128) && (BN==64 || BN==128));
    static_assert(Waves==4 || Waves==8);
    static_assert(BM==128 || BN==128);
    constexpr int wm = Waves==8 && BM==128 ? 4 : 2;
    constexpr int wn = Waves/wm;
    constexpr int r = BM/wm, c = BN/wn;
    const int row = warpid()/wn, col = warpid()%wn;
    const int grid_n = out.cols()/BN;
    const auto [bm,bn] = raster<Group>(blockIdx.x,out.rows()/BM,grid_n);
    __shared__ detail::panel as[2][BM/64], bs[2][BN/64];
    detail::operand<BM,Waves,VA> next_a;
    detail::operand<BN,Waves,VB> next_b;
#ifdef KITTENS_GFX936
    rt_fl<r,c,kittens::detail::mmac_native_l> acc;
#else
    rt_fl<r,c,col_l> acc;
#endif
    zero(acc);
    next_a.prefetch(a,bm,0);
    next_b.prefetch(bt,bn,0);
    next_a.commit(as[0]);
    next_b.commit(bs[0]);
    __syncthreads(); // Publish slot 0.
    const int tiles = a.cols()/32;
    int cur = 0;
    for (int t=1; t<tiles; ++t) {
        next_a.prefetch(a,bm,t*32);
        next_b.prefetch(bt,bn,t*32);
        arch::schedule_boundary();
        rt_bf<r,32> x;
        rt_bf<c,32> y;
        detail::fragment(x,as[cur],row);
        detail::fragment(y,bs[cur],col);
#ifdef KITTENS_GFX936
        kittens::detail::mma_accumulate(acc,x,y,acc);
#else
        mma_ABt(acc,x,y,acc);
#endif
        arch::schedule_boundary();
        // Slot 1 is initially free. Each subsequent reuse follows the
        // barrier at which every wave finished reading the old slot.
        cur ^= 1;
        next_a.commit(as[cur]);
        next_b.commit(bs[cur]);
        __syncthreads(); // Publish t and retire reads of t-1.
    }
    rt_bf<r,32> x;
    rt_bf<c,32> y;
    detail::fragment(x,as[cur],row);
    detail::fragment(y,bs[cur],col);
#ifdef KITTENS_GFX936
    kittens::detail::mma_accumulate(acc,x,y,acc);
    arch::schedule_boundary();
    rt_fl<r,c,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    store(out,dst,{bm*wm+row,bn*wn+col});
#else
    mma_ABt(acc,x,y,acc);
    if constexpr (VectorOut) detail::lds_pk(out,acc,{bm*wm+row,bn*wn+col},as);
    else store(out,acc,{bm*wm+row,bn*wn+col});
#endif
    return;
}

// One 32 KiB LDS buffer holds both K32 halves of a 128x128x64 tile.
// Prefetch both halves together, then accumulate them in K order.
#ifdef KITTENS_GFX938
template<int Group, bool VectorOut = false>
#else
template<int Group>
#endif
__global__ __launch_bounds__(512) void gemm_large_bk64(matrix a, matrix bt, matrix out) {
    const int row = warpid()/2, col = warpid()%2;
    const auto [bm,bn] = raster<Group>(blockIdx.x,out.rows()/128,out.cols()/128);
    __shared__ detail::panel as[2][2], bs[2][2];
    detail::operand<128,8,true> next_a[2], next_b[2];
    rt_fl<32,64,kittens::detail::acc_layout> acc;
    zero(acc);
    auto prefetch = [&](int k) {
#pragma unroll
        for (int h=0; h<2; ++h) {
            next_a[h].prefetch(a,bm,k+32*h);
            next_b[h].prefetch(bt,bn,k+32*h);
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int h=0; h<2; ++h) {
            next_a[h].commit(as[h]);
            next_b[h].commit(bs[h]);
        }
    };
    auto consume = [&]() {
#pragma unroll
        for (int h=0; h<2; ++h) {
            rt_bf<32,32> x;
            rt_bf<64,32> y;
            detail::fragment<32,64>(x,as[h],row);
            detail::fragment<64,64>(y,bs[h],col);
#ifdef KITTENS_GFX936
            kittens::detail::mma_accumulate(acc,x,y,acc);
#else
            mma_ABt(acc,x,y,acc);
#endif
            if (h==0) arch::schedule_boundary();
        }
    };
    prefetch(0);
    commit();
    __syncthreads();
    for (int t=1; t<a.cols()/64; ++t) {
        prefetch(64*t);
        arch::schedule_boundary();
        consume();
        arch::schedule_boundary();
        __syncthreads(); // Retire all reads before overwriting either half.
        commit();
        __syncthreads(); // Publish both halves to all eight waves.
    }
    consume();
#ifdef KITTENS_GFX936
    arch::schedule_boundary();
    rt_fl<32,64,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    store(out,dst,{bm*4+row,bn*2+col});
#else
    if constexpr (VectorOut) detail::lds_pk(out,acc,{bm*4+row,bn*2+col},as);
    else store(out,acc,{bm*4+row,bn*2+col});
#endif
    return;
}

inline bool fits_i32_elements(matrix x) {
    return int64_t(x.rows()) * int64_t(x.cols()) <= INT_MAX;
}

// Eight waves share six 64x32 panels in a single 24 KiB LDS buffer.
#ifdef KITTENS_GFX938
template<int Group, bool VectorOut = false>
#else
template<int Group>
#endif
__global__ __launch_bounds__(512) void gemm_large_256x128(matrix a, matrix bt, matrix out) {
    const int w = __builtin_amdgcn_readfirstlane(warpid());
    const int row = w/2, col = w%2;
    const auto [bm,bn] = raster<Group>(blockIdx.x,out.rows()/256,out.cols()/128);
    __shared__ detail::panel as[4], bs[2];
    detail::operand<256,8,true> next_a;
    detail::operand<128,8,true> next_b;
    rt_fl<64,64,kittens::detail::acc_layout> acc;
    zero(acc);
    auto prefetch = [&](int k) {
        detail::fetch_256x128(next_a,a,bm,k);
        detail::fetch_256x128(next_b,bt,bn,k);
    };
    auto commit = [&]() {
        next_a.commit(as);
        next_b.commit(bs);
    };
    auto consume = [&]() {
#pragma unroll
        for (int h=0; h<2; ++h) {
            rt_bf<64,16> x, y;
            detail::read16(x,as[row],h);
            detail::read16(y,bs[col],h);
#ifdef KITTENS_GFX936
            kittens::detail::mma_accumulate(acc,x,y,acc);
#else
            mma_ABt(acc,x,y,acc);
#endif
            if (h==0) arch::schedule_boundary();
        }
    };
    prefetch(0);
    commit();
    __syncthreads();
    for (int t=1; t<a.cols()/32; ++t) {
        prefetch(t*32);
        arch::schedule_boundary();
        consume();
        arch::schedule_boundary();
        __syncthreads(); // Retire all reads before reusing the panels.
        commit();
        __syncthreads(); // Publish the next K32 tile to all eight waves.
    }
    consume();
#ifdef KITTENS_GFX936
    arch::schedule_boundary();
    rt_fl<64,64,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    store(out,dst,{bm*4+row,bn*2+col});
#else
    if constexpr (VectorOut) detail::lds_pk(out,acc,{bm*4+row,bn*2+col},as);
    else store(out,acc,{bm*4+row,bn*2+col});
#endif
    return;
}

template<int BM, int BN, int Waves, int Group=1>
inline void launch_large(matrix a, matrix bt, matrix out, hipStream_t stream) {
    const int blocks = (out.rows()/BM)*(out.cols()/BN);
    if (group<4>::aligned(a,0)) {
        if (group<4>::aligned(bt,0)) {
#ifdef KITTENS_GFX938
            if constexpr (BM==128 && BN==128 && Waves==8 && Group==1) {
                if (group<4>::aligned(out,0)) {
                    if (a.cols()%64==0)
                        gemm_large_bk64<Group,true><<<blocks,512,0,stream>>>(a,bt,out);
                    else
                        gemm_large<BM,BN,Waves,Group,true,true,true><<<blocks,512,0,stream>>>(a,bt,out);
                    HK_CHECK(hipGetLastError());
                    return;
                }
            }
#endif
            if (BM==128 && BN==128 && Waves==8 && a.cols()%64==0)
                gemm_large_bk64<Group><<<blocks,512,0,stream>>>(a,bt,out);
            else
                gemm_large<BM,BN,Waves,Group,true,true><<<blocks,Waves*64,0,stream>>>(a,bt,out);
        } else gemm_large<BM,BN,Waves,Group,true,false><<<blocks,Waves*64,0,stream>>>(a,bt,out);
    } else {
        if (group<4>::aligned(bt,0))
            gemm_large<BM,BN,Waves,Group,false,true><<<blocks,Waves*64,0,stream>>>(a,bt,out);
        else gemm_large<BM,BN,Waves,Group,false,false><<<blocks,Waves*64,0,stream>>>(a,bt,out);
    }
    HK_CHECK(hipGetLastError());
    return;
}

namespace detail {
using small_acc = rt_fl<32,32,kittens::detail::acc_layout>;

// Keep native slots until the final store. C can start at any BF16 offset.
__device__ inline void store_small(matrix out, const small_acc& acc, int tile) {
    const int n = out.cols()/64;
    const int row = 2*(tile/n)+warpid()/2, col = 2*(tile%n)+warpid()%2;
#ifdef KITTENS_GFX938
    direct_pk(out,acc,{row,col});
#else
    arch::schedule_boundary();
    rt_fl<32,32,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    store(out,dst,{row,col});
#endif
    return;
}
} // namespace detail

// Four waves share one pair of K64 panels per operand. Each split owns a
// contiguous interval of K64 steps, including when the division is uneven.
template<bool Split>
__global__ __launch_bounds__(256) void gemm_small_bk64(matrix a, matrix bt, matrix out,
                                                       arch::f32x4* partial, int splits) {
    const int pid = blockIdx.x, tile = Split ? pid/splits : pid;
    const int part = pid-tile*splits, steps = a.cols()/64;
    const int first = Split ? steps*part/splits : 0;
    const int end = Split ? steps*(part+1)/splits : steps;
    const int n = bt.rows()/64, row = (tile/n)*64, col = (tile%n)*64;
    __shared__ detail::panel as[2], bs[2];
    detail::team::transfer<64,32,true> x[2], y[2];
    detail::small_acc acc;
    zero(acc);
    auto prefetch = [&](int t) {
#pragma unroll
        for (int h=0; h<2; ++h) {
            x[h].prefetch(a,{row,t*64+32*h});
            y[h].prefetch(bt,{col,t*64+32*h});
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int h=0; h<2; ++h) {
            x[h].commit(as[h]);
            y[h].commit(bs[h]);
        }
    };
    auto consume = [&]() {
#pragma unroll
        for (int h=0; h<2; ++h) {
            rt_bf<32,32> u,v;
            load(u,subtile_inplace<32,32>(as[h],{warpid()/2,0}));
            load(v,subtile_inplace<32,32>(bs[h],{warpid()%2,0}));
            kittens::detail::mma_accumulate(acc,u,v,acc);
            if (h==0) arch::schedule_boundary();
        }
    };
    prefetch(first);
    commit();
    detail::team::sync();
    for (int t=first+1; t<end; ++t) {
        prefetch(t);
        arch::schedule_boundary();
        consume();
        arch::schedule_boundary();
        detail::team::sync(); // Retire both halves before overwriting LDS.
        commit();
        detail::team::sync();
    }
    consume();
    if constexpr (Split) {
        // One plane per fragment, with adjacent float4 vectors across lanes.
#pragma unroll
        for (int i=0; i<4; ++i)
            partial[(pid*4+i)*256+threadIdx.x] =
                std::bit_cast<arch::f32x4>(acc.tiles[i/2][i%2].data);
    } else {
        detail::store_small(out,acc,tile);
    }
    return;
}

// One block per output tile. Always add the partials in increasing K order.
template<class V>
__global__ __launch_bounds__(256) void gemm_reduce(const V* partial, matrix out, int splits) {
    const int first = blockIdx.x*splits;
    V sum[4];
#pragma unroll
    for (int i=0; i<4; ++i)
        sum[i] = partial[(4*first+i)*256+threadIdx.x];
#pragma unroll 1
    for (int s=first+1; s<first+splits; ++s) {
#pragma unroll
        for (int i=0; i<4; ++i)
            sum[i] += partial[(4*s+i)*256+threadIdx.x];
    }
    detail::small_acc acc;
#pragma unroll
    for (int i=0; i<4; ++i)
        __builtin_memcpy(acc.tiles[i/2][i%2].data,&sum[i],sizeof(V));
    detail::store_small(out,acc,blockIdx.x);
    return;
}
} // namespace hk_gemm
