// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kittens.cuh"
#ifdef FP16_FIRST
#include "kernels/hcu/gemm/fp16fp32/kernel.cuh"
#include "kernels/hcu/gemm/bf16fp32/kernel.cuh"
#else
#include "kernels/hcu/gemm/bf16fp32/kernel.cuh"
#include "kernels/hcu/gemm/fp16fp32/kernel.cuh"
#endif

void smoke_gemm(hk_gemm::matrix a, hk_gemm::matrix b, hk_gemm::matrix c,
                hk_gemm::hf_matrix x, hk_gemm::hf_matrix y, hk_gemm::hf_matrix z,
                hipStream_t stream) {
    hk_gemm::launch(a,b,c,stream);
    hk_gemm::launch(x,y,z,stream);
    return;
}

using namespace kittens;
using view = gl<bf16,-1,-1,-1,-1>;
using half_view = gl<half,-1,-1,-1,-1>;
static_assert(std::is_same_v<rt_hf<16,16>::dtype,half_2>);

__global__ void smoke_half(half_view a, half_view bt, half_view out) {
    rt_hf<16,16> x, y;
    rt_fl<16,16,col_l> acc;
    load(x,a,{0,0});
    load(y,bt,{0,0});
    zero(acc);
    mma_ABt(acc,x,y,acc);
    store(out,acc,{0,0});
    return;
}

__global__ void smoke(view a, view bt, view out) {
    (void)a; (void)bt; (void)out; // Negative branches use only a subset.
#if defined(BAD_TYPE)
    rt<int,16,16,row_l> invalid;
    (void)invalid;
#elif defined(BAD_NATIVE_STORE)
    rt_fl<16,16,detail::mmac_native_l> x;
    store(out,x,{0,0});
#elif defined(BAD_NATIVE_MMA)
    rt_fl<16,16,detail::mmac_native_l> x;
    rt_bf<16,16> y;
    mma_ABt(x,y,y,x);
#elif defined(BAD_LAYOUT)
    rt_bf<16,16,ducks::st_layout::row> invalid;
    (void)invalid;
#elif defined(BAD_HALF_LAYOUT)
    rt_hf<16,16,ducks::st_layout::row> invalid;
    (void)invalid;
#elif defined(BAD_NATIVE_INPUT)
    rt_bf<16,16,detail::mmac_native_l> invalid;
    (void)invalid;
#elif defined(BAD_TRANSPOSE)
    rt_hf<16,32> x;
    transpose_inplace(x);
#elif defined(BAD_SLICE)
    rt_fl<48,16> x;
    (void)subtile_inplace<32>(x,0);
#elif defined(BAD_FLOAT_MMA)
    rt_fl<16,16> x;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,x,c);
#elif defined(BAD_HALF_ACC)
    rt_hf<16,16> x;
    mma_ABt(x,x,x,x);
#elif defined(BAD_MIXED_MMA)
    rt_hf<16,16> x;
    rt_bf<16,16> y;
    rt_fl<16,16,col_l> acc;
    mma_ABt(acc,x,y,acc);
#elif defined(BAD_AB_LAYOUT)
    rt_bf<16,16,col_l> x;
    rt_bf<16,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AB(c,x,y,c);
#elif defined(BAD_AB_K)
    rt_bf<16,16,row_l> x;
    rt_bf<32,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AB(c,x,y,c);
#elif defined(BAD_ABt_LAYOUT)
    rt_bf<16,16,col_l> x;
    rt_bf<16,16,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,y,c);
#elif defined(BAD_ABt_K)
    rt_bf<16,16,row_l> x;
    rt_bf<16,32,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_ABt(c,x,y,c);
#elif defined(BAD_AtB_LAYOUT)
    rt_bf<16,16,row_l> x;
    rt_bf<16,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtB(c,x,y,c);
#elif defined(BAD_AtB_K)
    rt_bf<16,16,col_l> x;
    rt_bf<32,16,col_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtB(c,x,y,c);
#elif defined(BAD_AtBt_LAYOUT)
    rt_bf<16,16,row_l> x;
    rt_bf<16,16,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtBt(c,x,y,c);
#elif defined(BAD_AtBt_K)
    rt_bf<16,16,col_l> x;
    rt_bf<16,32,row_l> y;
    rt_fl<16,16,col_l> c;
    mma_AtBt(c,x,y,c);
#elif defined(BAD_LOAD_COORD)
    rt_bf<16,16> x;
    load(x,a,coord<rt_bf<16,32>>{1,2});
#elif defined(BAD_STORE_COORD)
    rt_fl<16,16,col_l> acc;
    zero(acc);
    store(out,acc,coord<rt_bf<16,16>>{1,2});
#elif defined(BAD_GROUP_COORD)
    __shared__ st_bf<32,32> tile;
    group<4>::load(tile,a,coord<rt_bf<32,32>>{1,2});
#elif defined(BAD_ST_SHAPE)
    __shared__ st_bf<64,32> tall;
    __shared__ st_bf<32,16> narrow;
    rt_bf<32,32> x;
    load(x,tall);
    load(x,narrow);
#else
    rt_bf<16,16,row_l> x, y;
    rt_fl<16,16,col_l> acc;
    load(x,a,{0,0});
    load(y,bt,{0,0,0,0});
    zero(acc);
    mma_ABt(acc,x,y,acc);
    store(out,acc,{0,0,0,0});
#endif
    return;
}
