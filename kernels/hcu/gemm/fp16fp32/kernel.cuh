// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../shared/kernel.cuh"

namespace hk_gemm {
namespace detail {
// Both inputs are vector aligned. Only G1 benefits from a vector K32 epilogue.
template<int Group>
inline void launch_aligned_half(hf_matrix a, hf_matrix bt, hf_matrix out,
                                int grid, hipStream_t stream) {
    const int k = a.cols();
    if (k%64==0) {
        if (k<=4096 && G::aligned(out,0))
            gemm_large_bk64<Group,true><<<grid,512,0,stream>>>(a,bt,out);
        else
            gemm_large_bk64<Group><<<grid,512,0,stream>>>(a,bt,out);
    } else {
        if constexpr (Group==1) {
            if (k<=2048 && G::aligned(out,0)) {
                gemm_large<128,128,8,1,true,true,true><<<grid,512,0,stream>>>(a,bt,out);
                return;
            }
        }
        gemm_large<128,128,8,Group,true,true><<<grid,512,0,stream>>>(a,bt,out);
    }
    return;
}
} // namespace detail

inline void launch(hf_matrix a, hf_matrix bt, hf_matrix out, hipStream_t stream) {
    const int m = a.rows(), n = bt.rows(), k = a.cols();
    validate(m,n,k);
    if (bt.cols()!=k || out.rows()!=m || out.cols()!=n)
        throw std::invalid_argument("expected A[M,K], Bt[N,K], C[M,N]");
    if (overlaps(out,a) || overlaps(out,bt))
        throw std::invalid_argument("C must not overlap A or Bt");
    if (m%64 || n%64 || k%32) {
        const int blocks = tile_count(m,64)*tile_count(n,64);
        gemm_masked<<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
        HK_CHECK(hipGetLastError());
        return;
    }
    const bool va = G::aligned(a,0), vb = G::aligned(bt,0);
    if (m%256==0 && n%128==0 && k>=1024 && va && vb) {
        const int grid = (m/256)*(n/128);
        if (grid>=128*tile_count(grid,144) && fits_i32_elements(a) && fits_i32_elements(bt)) {
#ifdef KITTENS_GFX938
            constexpr int vector_limit = 3072;
#else
            constexpr int vector_limit = 4096;
#endif
            if (k<=vector_limit && G::aligned(out,0))
                gemm_large_256x128<4,true><<<grid,512,0,stream>>>(a,bt,out);
            else
                gemm_large_256x128<4><<<grid,512,0,stream>>>(a,bt,out);
            HK_CHECK(hipGetLastError());
            return;
        }
    }
    if (m%128==0 && n%128==0) {
        const int gm = m/128, gn = n/128, grid = gm*gn;
#ifdef KITTENS_GFX938
        const bool large = grid>=128;
        const bool wide = gm>=32 && gn>=56 && k>=2048;
#else
        const bool large = (k>=1024 && grid>80) ||
                           (k>=512 && grid>=120 && (grid<=160 || grid>=192));
        const bool wide = gm>=24 && gn>=56 && k>=2048;
#endif
        if (large) {
            if (va && vb) {
#ifdef KITTENS_GFX936
                if (wide && k<4096) detail::launch_aligned_half<8>(a,bt,out,grid,stream);
                else
#endif
                if (wide) detail::launch_aligned_half<4>(a,bt,out,grid,stream);
                else detail::launch_aligned_half<1>(a,bt,out,grid,stream);
            } else if (va) gemm_large<128,128,8,1,true,false><<<grid,512,0,stream>>>(a,bt,out);
            else if (vb) gemm_large<128,128,8,1,false,true><<<grid,512,0,stream>>>(a,bt,out);
#ifdef KITTENS_GFX936
            else if (wide) gemm_large<128,128,8,4,false,false><<<grid,512,0,stream>>>(a,bt,out);
#endif
            else gemm_large<128,128,8,1,false,false><<<grid,512,0,stream>>>(a,bt,out);
            HK_CHECK(hipGetLastError());
            return;
        }
    }

    const int blocks = (m/64)*(n/64);
    if (blocks<=192 && k>=512 && k<=8192 && k%64==0 && va && vb) {
        const bool split = (blocks<=24 && k>=2048) || (blocks<=64 && k>=3072 && k<=6144) ||
                           (blocks<=32 && k>6144);
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        // A graph must not retain a pointer leased from the shared pool.
        if (split && hipStreamIsCapturing(stream,&cap)==hipSuccess && cap==hipStreamCaptureStatusNone) {
            const int parts = std::min({16,detail::max_partials/blocks,k/256});
            detail::Lease workspace(stream,blocks*parts);
            gemm_small_bk64<true><<<blocks*parts,256,0,stream>>>(a,bt,out,workspace.data(),parts);
            HK_CHECK(hipGetLastError());
            gemm_reduce<<<blocks,256,0,stream>>>(workspace.data(),out,parts);
            HK_CHECK(hipGetLastError());
            workspace.release();
        } else {
            gemm_small_bk64<false><<<blocks,256,0,stream>>>(a,bt,out,nullptr,1);
            HK_CHECK(hipGetLastError());
        }
        return;
    }
    if (va && vb) {
#ifdef KITTENS_GFX938
        const bool vector = blocks>=128 && k<=256 && k%64==0;
#else
        const bool vector = blocks>=256 && k<=256;
#endif
        if (vector && G::aligned(out,0))
            gemm<true,true,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
        else
            gemm<true,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    } else if (va) gemm<true,false><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    else if (vb) gemm<false,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    else gemm<false,false><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_gemm
