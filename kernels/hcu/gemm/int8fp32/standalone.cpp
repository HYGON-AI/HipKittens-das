// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.


#include "kernel.cuh"
#include "quant.cuh"
#include "tests/common/test.hpp"

namespace {
using namespace kittens;
using test::buffer;
using hk_int8::launch;
using Q=hk_int8::quantization;
using G=hk_int8::group_k;
constexpr int m=65, n=131, k=257, off=17;

void check(bool ok) {
    if (!ok) throw std::runtime_error("INT8 standalone mismatch");
    return;
}

template<class D>
void scaled(hipStream_t st) {
    buffer<int8> a(std::vector<int8>(off+m*k,3)), b(std::vector<int8>(off+n*k,-2));
    buffer<float> s(std::vector<float>(off+3*n,0.5f));
    buffer<D> z(off+m*n);
    const auto x=a.matrix(m,k,off), y=b.matrix(n,k,off);
    auto out=z.matrix(m,n,off);
    for (int i=0;i<5;++i) {
        if (i==0) launch(x,y,out,s.matrix(1,1,off),s.matrix(1,1,off),st);
        if (i==1) launch(x,y,out,s.matrix(m,1,off),s.matrix(1,n,off),st);
        if (i==2) launch(x,y,out,s.matrix(m,3,off),s.matrix(2,3,off),G::k128,st);
        if (i==3) launch(x,y,out,s.matrix(3,m,off),s.matrix(2,3,off),G::k128_col_a,st);
        if (i==4) launch(x,y,out,s.matrix(m,3,off),s.matrix(n,3,off),G::k128,st);
        HK_CHECK(hipStreamSynchronize(st));
        const auto data=z.read();
        float expected=-1.5f*k;
        if constexpr (std::is_same_v<D,bf16>) expected=test::expand(test::quantize(expected));
        for (int j=off;j<off+m*n;++j) check(test::expand(data[j])==expected);
    }
    return;
}

template<class T, class D>
void quant(hipStream_t st) {
    T one;
    if constexpr (std::is_same_v<T,bf16>) one=test::quantize(1.f);
    else one=std::bit_cast<half>(test::fp16_reference_bits(1.f));
    buffer<T> x(std::vector<T>(off+m*k,one));
    buffer<D> y(off+m*k);
    buffer<float> s(off+m*3);
    for (auto mode : {Q::token,Q::group128,Q::group128_col}) {
        int g=mode==Q::token ? 1 : 3;
        auto sc=mode==Q::group128_col ? s.matrix(g,m,off) : s.matrix(m,g,off);
        hk_int8::dynamic_quant(x.matrix(m,k,off),y.matrix(m,k,off),sc,mode,st);
        HK_CHECK(hipStreamSynchronize(st));
        const auto data=y.read();
        const auto scale=s.read();
        constexpr bool integer=std::is_same_v<D,int8>;
        for (int j=off;j<off+m*k;++j) check(std::bit_cast<uint8_t>(data[j])==(integer ? 127 : 126));
        for (int j=off;j<off+m*g;++j) check(scale[j]==1.f/(integer ? 127 : 448));
    }
    return;
}

template<class F>
void reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid argument accepted");
}

void integer(hipStream_t st) {
    constexpr int w=131072;
    buffer<int8> x(std::vector<int8>(64*w,-128));
    buffer<int32> z(64*64);
    auto a=x.matrix(64,w);
    launch(a,a,z.matrix(64,64),st);
    HK_CHECK(hipStreamSynchronize(st));
    for (int i : z.read()) check(i==INT32_MIN);
    reject([&]{ launch(a,a,z.matrix(64,65),st); return; });
    reject([&]{ launch(a,a,hk_int8::matrix<int32>{reinterpret_cast<int32*>(x.ptr),1,1,64,64},st); return; });
    reject([&]{ launch(x.matrix(INT_MAX,1),x.matrix(INT_MAX,1),z.matrix(INT_MAX,INT_MAX),st); return; });
    reject([&]{ launch(x.matrix(64,0),x.matrix(64,0),z.matrix(64,64),st); return; });
    return;
}
} // namespace

int main() {
    hipStream_t st;
    HK_CHECK(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
    integer(st);
    scaled<bf16>(st);
    scaled<half>(st);
    scaled<float>(st);
    quant<bf16,int8>(st);
    quant<half,int8>(st);
#ifdef KITTENS_GFX938
    quant<bf16,fp8e4m3>(st);
    quant<half,fp8e4m3>(st);
#endif
    HK_CHECK(hipStreamDestroy(st));
    std::cout<<"PASS integer wrap, five scaled modes, dynamic quantization and guards\n";
    return 0;
}
