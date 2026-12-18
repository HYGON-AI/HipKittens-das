// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "masked.cuh"
#include "../shared/kernel.cuh"

namespace hk_gemm {
inline void launch(matrix a, matrix bt, matrix out, hipStream_t stream) {
    validate(a.rows(),bt.rows(),a.cols());
    if (bt.cols()!=a.cols() || out.rows()!=a.rows() || out.cols()!=bt.rows())
        throw std::invalid_argument("expected A[M,K], Bt[N,K], C[M,N]");
    if (overlaps(out,a) || overlaps(out,bt))
        throw std::invalid_argument("C must not overlap A or Bt");
    if (a.rows()%64 || bt.rows()%64 || a.cols()%32) {
        const int blocks = tile_count(a.rows(),64)*tile_count(bt.rows(),64);
        gemm_masked<<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
        HK_CHECK(hipGetLastError());
        return;
    }
    if (a.rows()%256==0 && bt.rows()%128==0 && a.cols()>=1024) {
        const int grid = (a.rows()/256)*(bt.rows()/128);
        // Avoid a sparse last batch. Both targets benefit from at least
        // 128 blocks on average per batch of up to 144 (two per gfx938 CU).
        if (grid>=128*tile_count(grid,144) && G::aligned(a,0) && G::aligned(bt,0) &&
            fits_i32_elements(a) && fits_i32_elements(bt)) {
#ifdef KITTENS_GFX938
            // At large K the extra LDS exchange no longer pays for itself.
            if (a.cols()<=3072 && G::aligned(out,0))
                gemm_large_256x128<4,true><<<grid,512,0,stream>>>(a,bt,out);
            else
#endif
                gemm_large_256x128<4><<<grid,512,0,stream>>>(a,bt,out);
            HK_CHECK(hipGetLastError());
            return;
        }
    }
#ifdef KITTENS_GFX938
    // A 32 KiB block permits at most two groups per CU on gfx938.
    // Keep the four-wave kernel for partial large tiles and short grids.
    if (a.rows()%128==0 && bt.rows()%128==0 && (a.rows()/128)*(bt.rows()/128)>=128) {
        const int gm = a.rows()/128, gn = bt.rows()/128;
        // Group M rows only on wide, deep grids with two vector operands.
        // The scalar paths and smaller grids measured better in row order.
        if (gm>=32 && gn>=56 && a.cols()/32>=64 && G::aligned(a,0) && G::aligned(bt,0)) {
            if (a.cols()%64==0 && G::aligned(out,0))
                gemm_large_bk64<4,true><<<gm*gn,512,0,stream>>>(a,bt,out);
            else if (a.cols()%64==0)
                gemm_large_bk64<4><<<gm*gn,512,0,stream>>>(a,bt,out);
            else
                gemm_large<128,128,8,4,true,true><<<gm*gn,512,0,stream>>>(a,bt,out);
            HK_CHECK(hipGetLastError());
        } else {
            launch_large<128,128,8,1>(a,bt,out,stream);
        }
        return;
    }
#else
    // BW1000 (80 CUs): short reductions need more groups to amortize the
    // large tile. Avoid the measured slowdown just above two groups per CU.
    if (a.rows()%128==0 && bt.rows()%128==0) {
        const int gm = a.rows()/128, gn = bt.rows()/128, k = a.cols();
        const int grid = gm*gn;
        const bool deep = k>=1024 && grid>80;
        const bool medium = k>=512 && grid>=120 && (grid<=160 || grid>=192);
        if (deep || medium) {
            // Raster grouping was measured for matching alignment only.
            if (gm>=24 && gn>=56 && k>=2048) {
                const bool va = G::aligned(a,0), vb = G::aligned(bt,0);
                if (va && vb) {
                    if (k<4096) {
                        if (k%64==0)
                            gemm_large_bk64<8><<<grid,512,0,stream>>>(a,bt,out);
                        else
                            gemm_large<128,128,8,8,true,true><<<grid,512,0,stream>>>(a,bt,out);
                    } else if (k%64==0) {
                        gemm_large_bk64<4><<<grid,512,0,stream>>>(a,bt,out);
                    } else {
                        gemm_large<128,128,8,4,true,true><<<grid,512,0,stream>>>(a,bt,out);
                    }
                    HK_CHECK(hipGetLastError());
                    return;
                }
                if (!va && !vb) {
                    gemm_large<128,128,8,4,false,false><<<grid,512,0,stream>>>(a,bt,out);
                    HK_CHECK(hipGetLastError());
                    return;
                }
            }
            launch_large<128,128,8,1>(a,bt,out,stream);
            return;
        }
    }
#endif
    const int blocks=(a.rows()/64)*(bt.rows()/64);
    const int k = a.cols();
    if (blocks<=192 && k>=512 && k<=8192 && k%64==0 && G::aligned(a,0) && G::aligned(bt,0)) {
        const bool split = (blocks<=24 && k>=2048) || (blocks<=64 && k>=3072 && k<=6144);
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        // A captured graph must not retain an address from the event pool.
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
    // Every K step adds 32 BF16s. The two alignment decisions are invariant.
    if (G::aligned(a,0)) {
        if (G::aligned(bt,0)) {
#ifdef KITTENS_GFX938
            if (blocks<512 && G::aligned(out,0))
                gemm<true,true,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
            else
#endif
                gemm<true,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
        } else gemm<true,false><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    } else {
        if (G::aligned(bt,0)) gemm<false,true><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
        else gemm<false,false><<<blocks,G::GROUP_THREADS,0,stream>>>(a,bt,out);
    }
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_gemm
