// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "kernel.cuh"
#include "tests/common/test.hpp"

namespace {
using namespace test;
using namespace hk_gemm::epilogue;

template<class T> T encode(float x) {
    return std::bit_cast<T>(std::is_same_v<T,bf16>?reference_bits(x):fp16_reference_bits(x));
}

template<class T> __global__ void sweep(T* out) {
    int i=blockIdx.x*256+threadIdx.x;
    float x=impl::wide(std::bit_cast<T>(uint16_t(i)));
    out[i]=impl::narrow<T>(impl::activate(x));
    return;
}

template<class T> void all_codes() {
    buffer<T> dst(65536);
    sweep<<<256,256>>>(dst.ptr);
    finish();
    auto y=dst.read();
    int worst=0,count=0;
    for (int i=0;i<65536;i++) {
        double x=expand(std::bit_cast<T>(uint16_t(i)));
        if (!std::isfinite(x)) continue;
        auto ref=std::bit_cast<uint16_t>(encode<T>(float(x/(1+std::exp(-x)))));
        auto got=std::bit_cast<uint16_t>(y[i]);
        if ((ref^got)&0x8000) throw std::runtime_error("SiLU sign mismatch");
        worst=std::max(worst,std::abs(int(got)-int(ref)));
        count++;
    }
    std::cout<<"SiLU finite="<<count<<" max_ulp="<<worst<<" sign_errors=0\n";
    if (worst>int(std::is_same_v<T,bf16>)) throw std::runtime_error("SiLU accuracy");
    return;
}

template<class T>
void exercise(int m,int n,int k,int pad,hipStream_t stream) {
    using view_t=tensor<T>;
    auto data=[&](int size,float x) { return vector<T>(size+2*pad,encode<T>(x)); };
    auto clean=[&]() {
        auto v=data(m*n,-123);
        std::fill_n(v.begin()+pad,m*n,encode<T>(NAN));
        return v;
    };
    buffer<T> x(data(m*k,0.125f)),w(data(n*k,0.0625f)),extra(data(m*n,0.5f));
    view_t a{x.ptr+pad,{m,k}},bt{w.ptr+pad,{n,k}};
    buffer<float> factor(vector<float>(m,0.5f));
    for (int i=0;i<15;i++) {
        op mode=op(i);
        int width=i==7 || i==8 ? n/2:n;
        auto initial=clean();
        buffer<T> u(initial),v(initial);
        buffer<float> inv(vector<float>(m,NAN));
        options<T> o{};
        double z=k/128.,h=z;
        auto swish=[](double val) { return val/(1+std::exp(-val)); };
        if (i==1) h=swish(h);
        if (i==2) { o.alpha=number(0.25f); h*=0.25; }
        if (i==3) { o.bias={extra.ptr,{n}}; h+=0.5; }
        if (i==4 || i>=13) { o.residual={extra.ptr,{m,n}}; h+=0.5; }
        if (i==5 || i==6 || i==8 || i==10 || i==11) { o.r={factor.ptr,{m}}; h*=0.5; }
        if (i==6 || i==14) o.gamma={extra.ptr,{n}};
        if (i==6) h*=0.5;
        if (i==7 || i==8) h=swish(h)*h;
        if (i>=9 && i<=11) o.cos_sin={extra.ptr,{m,2}};
        if (i==11) {
            o.wk=bt;
            o.wv=bt;
            o.out_k={u.ptr+pad,{m,n}};
            o.out_v={v.ptr+pad,{m,n}};
        }
        if (i>=12) o.r={inv.ptr,{m}};
        if (i==14) o.hg={u.ptr+pad,{m,n}};
        auto blank=data(m*width,-123);
        std::fill_n(blank.begin()+pad,m*width,encode<T>(NAN));
        buffer<T> primary(blank);
        launch(mode,a,bt,view_t{primary.ptr+pad,{m,width}},o,stream);
        HK_CHECK(hipStreamSynchronize(stream));
        auto verify=[&](buffer<T>& result,int cols,double value,bool rotate) {
            auto values=result.read();
            for (int j=0;j<m*cols+2*pad;j++) {
                double ref=j<pad || j>=pad+m*cols ? -123 :
                           rotate && (j-pad)%2 ? 0 : value;
                if (expand(values[j])!=expand(encode<T>(float(ref))))
                    throw std::runtime_error("output or guard mismatch");
            }
        };
        verify(primary,width,h,i>=9 && i<=11);
        if (i==11) { verify(u,n,h,true); verify(v,n,h,false); }
        if (i==14) verify(u,n,h*0.5,false);
        if (i>=12) for (float value : inv.read())
            if (!(std::abs(value*std::sqrt(h*h+1.e-5)-1)<3.e-6)) throw std::runtime_error("RMS");
    }
    return;
}
template<class T> void test_type(hipStream_t st) {
    all_codes<T>();
    exercise<T>(17,130,33,9,st);
    exercise<T>(64,128,4096,0,st);
    exercise<T>(128,128,64,0,st);
    exercise<T>(1,64,2048,9,st);
    buffer<T> a(256),w(256),out(256);
    tensor<T> x{a.ptr,{16,16}},bt{w.ptr,{16,16}},y{out.ptr,{16,16}};
    auto reject=[&](auto fn) {
        try { fn(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid request");
    };
    reject([&] { launch(op::silu,x,bt,x); });
    reject([&] { launch(op::bias,x,bt,y); });
    reject([&] { launch(op::noop,x,bt,tensor<T>{out.ptr+255,{16,16}}); });
    reject([&] { launch(op::rope,x,bt,y); });
    reject([&] { launch(op::qkv,x,bt,y); });
    reject([&] { launch(op::inv_rms,x,bt,y); });
    reject([&] { launch(op::scale,x,bt,y); });
    reject([&] { launch(op::swiglu,x,bt,y); });
    return;
}
} // namespace

int main() {
    hipStream_t stream;
    HK_CHECK(hipStreamCreate(&stream));
    test_type<kittens::bf16>(stream);
    test_type<kittens::half>(stream);
    HK_CHECK(hipStreamDestroy(stream));
    std::cout<<"PASS epilogue 120 cases, 16 rejections\n";
    return 0;
}
