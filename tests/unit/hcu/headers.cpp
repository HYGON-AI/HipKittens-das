// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kittens.cuh"
using namespace kittens;
using view = gl<bf16,-1,-1,-1,-1>;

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
    rt_bf<16,16,col_l> invalid;
    (void)invalid;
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
