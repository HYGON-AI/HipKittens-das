// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "tests/common/test.hpp"
#include "kernels/hcu/gemm/int8fp32/quant.cuh"

namespace integer_tests {
using namespace test;

// Test the encoder directly. A normalized finite row cannot produce 127.5.
__global__ void encode_halfway(const float* input,int8* output) {
    if (laneid()<10) output[laneid()]=hk_int8::detail::encode<int8>(input[laneid()]);
    return;
}

inline void rounding() {
    vector<float> values{.5f,1.5f,2.5f,126.5f,127.5f,-.5f,-1.5f,-2.5f,-126.5f,-127.5f};
    const vector<int8> expected{0,2,2,126,127,0,-2,-2,-126,-127};
    buffer<float> input(values);
    buffer<int8> out(values.size());
    encode_halfway<<<1,64>>>(input.ptr,out.ptr);
    finish();
    if (out.read()!=expected) throw std::runtime_error("INT8 round-to-even or saturation");
    return;
}

template<class T>
__global__ void products(view<T> a, view<T> b, view<int32> c, view<int32> out) {
    rt<T,16,64> x, y;
    rt<T,64,16,col_l> xt, yt;
    rt_int32<16,16,col_l> init, d;
    load(x,a,{0,0}); load(y,b,{0,0}); load(init,c,{0,0});
    transpose(xt,x); transpose(yt,y);
    mma_AB(d,x,yt,init); store(out,d,{0,0});
    mma_AtB(d,xt,yt,init); store(out,d,{1,0});
    mma_AtBt(d,xt,y,init); store(out,d,{2,0});
    mma_ABt(init,x,y,init); store(out,init,{3,0});
    return;
}

template<class T>
__global__ void roundtrip(view<T> a, view<T> out) {
    __shared__ st<T,32,32> tile;
    __shared__ sv<T,32> v;
    rt<T,32,32> x, y;
    rt<T,32,32,col_l> col;
    load(x,a,{0,0});
    swap_layout(col,x);
    store(tile,col);
    __syncthreads();
    load(y,tile);
    store(out,y,{0,0});
    transpose_inplace(y);
    store(out,y,{1,0});
    transpose_sep(x,y);
    if constexpr (integer_byte<T>) {
        rt_fl<32,32> f;
        copy(f,x); copy(y,f);
    } else copy(y,x);
    copy(subtile_inplace<16>(x,1),subtile_inplace<16>(y,0));
    store(out,x,{2,0});
    rv<T,32> r;
    rv<T,32,ortho_l> o;
    rv<T,32,align_l> h;
    load(r,a); copy(o,r); copy(h,o);
    store(v,h);
    __syncthreads();
    load(r,v); store(out,r,coord<>{96,0});
    return;
}

template<class T>
__global__ void panel(view<T> a, view<T> out) {
    __shared__ st<T,64,64> s;
    group<4>::load(s,a,{0,0});
    group<4>::sync();
    group<4>::store(out,s,{0,0});
    return;
}

template<class T>
void check() {
    vector<T> a(4096),b(1024);
    for (int i=0;i<4096;++i) a[i]=T((i*31+i/32*11+7)%256-128);
    for (int i=0;i<1024;++i) b[i]=T((i*17+i/64*23+5)%256-128);
    if constexpr (std::is_same_v<T,int32>) a[12]=INT32_MIN+1;
    buffer<T> x(a), z(4096);
    panel<<<1,256>>>(x.matrix(64,64),z.matrix(64,64));
    finish();
    if (z.read()!=a) throw std::runtime_error("integer panel");
    roundtrip<<<1,64>>>(x.matrix(32,32),z.matrix(128,32));
    finish();
    auto vals=z.read();
    for (int i=0;i<1024;++i)
        if (vals[i]!=a[i] || vals[1024+i]!=a[32*(i%32)+i/32] ||
            vals[2048+i]!=a[i%512] || (i<32 && vals[3072+i]!=a[i]))
            throw std::runtime_error("integer layout, slice or vector");
    if constexpr (integer_byte<T>) {
        vector<int32> c(256);
        for (int i=0;i<256;++i) c[i]=i%3==0 ? INT32_MAX-i : i%3==1 ? INT32_MIN+i : i+1;
        buffer<T> y(b);
        buffer<int32> init(c), out(1024);
        products<<<1,64>>>(x.matrix(16,64),y.matrix(16,64),init.matrix(16,16),out.matrix(64,16));
        finish();
        auto result=out.read();
        for (int i=0;i<1024;++i) {
            uint32_t ref=c[i%256];
            for (int j=0;j<64;++j) ref+=int(a[(i/16%16)*64+j])*int(b[(i%16)*64+j]);
            if (uint32_t(result[i])!=ref) throw std::runtime_error("integer MMA");
        }
    }
    return;
}
} // namespace integer_tests
