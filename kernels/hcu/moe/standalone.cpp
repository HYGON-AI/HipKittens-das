// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#endif
#include "tests/common/test.hpp"
#include <cstring>

namespace {
using namespace hk_moe;
using test::buffer;
using std::vector;
using kittens::half;
using kittens::bf16;
using kittens::int8;

void expect(bool ok) {
    if (!ok) throw std::runtime_error("MoE reference mismatch");
    return;
}

template<class T> T one() {
    if constexpr (std::is_same_v<T,float>) return 1.f;
    else if constexpr (std::is_same_v<T,bf16>) return test::quantize(1.f);
    else if constexpr (std::is_same_v<T,half>) return std::bit_cast<half>(uint16_t(0x3c00));
    else if constexpr (std::is_same_v<T,int8>) return 1;
#ifdef KITTENS_GFX938
    else if constexpr (std::is_same_v<T,kittens::fp8e4m3>) return std::bit_cast<T>(uint8_t(0x38));
    else return std::bit_cast<T>(uint8_t(0x3c));
#endif
}

template<class T> void route() {
    buffer<T> a(vector<T>(2*259,one<T>()));
    buffer<int> ids(6);
    buffer<float> weights(6);
    for (int e:{8,259}) {
        topk(view<T>{a.ptr,{2,e}},{ids.ptr,{2,3}},{weights.ptr,{2,3}},
             {routing::softmax,true,3.f,{}});
        test::finish();
        expect(ids.read()==vector<int>({0,1,2,0,1,2}));
        for (auto f:weights.read()) expect(std::abs(f-1.f)<1.e-6f);
    }
    vector<float> bias(8,0.f);
    bias[6]=1.f;
    buffer<float> b(bias);
    topk(view<T>{a.ptr,{2,8}},{ids.ptr,{2,3}},{weights.ptr,{2,3}},
         {routing::sigmoid,false,1.f,{b.ptr,{8}}});
    test::finish();
    expect(ids.read()==vector<int>({6,0,1,6,0,1}));
    for (auto f:weights.read()) expect(std::abs(f-0.73105858f)<1.e-6f);
    return;
}

template<class T> void shuffle() {
    buffer<int> ids(vector<int>{2,1,-1,2,1,3}),o(4),map(6);
    buffer<float> v(vector<float>{2,3,7,4,5,9});
    for (int d:{13,64}) {
        buffer<T> a(vector<T>(3*d,one<T>())),b(8*d),z(3*d);
        permute(view<T>{a.ptr,{3,d}},{ids.ptr,{3,2}},view<T>{b.ptr,{8,d}},
                {o.ptr,{4}},{map.ptr,{3,2}});
        unpermute(view<T>{b.ptr,{8,d}},{map.ptr,{3,2}},{v.ptr,{3,2}},view<T>{z.ptr,{3,d}});
        test::finish();
        expect(o.read()==vector<int>({0,0,2,4}));
        expect(map.read()==vector<int>({2,0,-1,3,1,-1}));
        auto out=z.read();
        for (int i=0;i<3*d;++i) expect(test::expand(out[i])==(i/d==1 ? 4.f : 5.f));
    }
    return;
}

// Prefix replay with both empty and nonempty experts. The two weight
// scale grids deliberately disagree across a non-aligned gate boundary.
template<class T,class D> void product(bool gate,int pad,int m) {
    const int k=pad ? 129 : 128,n=131,e=4,p=gate?2:1,kg=pad?2:1;
    const int used=m-3;
    buffer<T> a(vector<T>(m*k+pad,one<T>())),w(vector<T>(e*p*n*k+pad,one<T>()));
    buffer<D> y(vector<D>(m*n+2*pad,one<D>()));
    vector<float> coeff(e*p*2*kg,1.f);
    for (int i=0;i<e*p*2*kg;++i) coeff[i]=1+((i/kg)%4);
    buffer<float> x(vector<float>(m*kg,1.f/128)),z(coeff);
    buffer<int> o(vector<int>{0,0,1,1,used});
    view<T> A{a.ptr+pad,{m,k}},W{w.ptr+pad,{e,p*n,k}};
    view<int> O{o.ptr,{e+1}};
    view<D> Y{y.ptr+pad,{m,n}};
    auto launch=[&]() {
        if constexpr (sizeof(T)==2) grouped_gemm(A,W,O,Y,gate);
        else {
            scales sc{{x.ptr,{kg,m}},{z.ptr,{e,p*2,kg}},scaling::block128,true};
            if constexpr (std::is_same_v<T,int8>) grouped_gemm(A,W,O,Y,sc,gate);
#ifdef KITTENS_GFX938
            else grouped_gemm_fp8(A,W,O,Y,sc,gate);
#endif
        }
        return;
    };
    launch();
    test::finish();
    auto out=y.read();
    for (int i=0;i<int(out.size());++i) {
        float ref=1.f;
        if (i>=pad && i<pad+used*n) {
            int row=(i-pad)/n,block=(i-pad)%n/128;
            int base=((row ? 3 : 1)*p*2+block)*kg;
            float q=sizeof(T)==2 ? float(k) : (k/128.f)*coeff[base];
            float u=sizeof(T)==2 ? float(k) : gate ? (k/128.f)*coeff[base+2*kg] : 0.f;
            ref=gate ? q/(1.f+std::exp(-q))*u : q;
        }
        float val=test::expand(out[i]);
        if (ref==1.f) expect(val==ref);
        else expect(std::abs(val-ref)<=std::abs(ref)*(std::is_same_v<D,half> ? .001f : .005f));
    }
    HK_CHECK(hipMemset(o.ptr,0,(e+1)*sizeof(int)));
    launch();
    test::finish();
    auto unchanged=y.read();
    expect(std::memcmp(out.data(),unchanged.data(),out.size()*sizeof(D))==0);
    return;
}

template<class T,class D=T> void suite() {
    for (bool gate:{false,true}) {
        product<T,D>(gate,17,13);
        product<T,D>(gate,0,13);
        product<T,D>(gate,0,131);
    }
    return;
}
} // namespace

int main() {
    route<half>(); route<bf16>(); route<float>();
    shuffle<bf16>(); shuffle<half>();
    suite<bf16>(); suite<half>();
    suite<int8,bf16>(); suite<int8,half>();
#ifdef KITTENS_GFX938
    suite<kittens::fp8e4m3,bf16>(); suite<kittens::fp8e4m3,half>();
    suite<kittens::bf8,bf16>(); suite<kittens::bf8,half>();
#endif
    std::cout<<"PASS MoE routing, reordering and grouped products\n";
    return 0;
}
