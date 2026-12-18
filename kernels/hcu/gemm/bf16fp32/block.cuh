// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../shared/block.cuh"

namespace hk_gemm {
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
} // namespace hk_gemm
