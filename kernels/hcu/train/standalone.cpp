// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#endif
#include "tests/common/test.hpp"

namespace {
using namespace hk_train;
using test::buffer;
using std::vector;

void expect(bool ok) {
    if (!ok) throw std::runtime_error("training reference mismatch");
    return;
}

template<class T> T number(float v) {
#ifdef KITTENS_GFX938
    if constexpr (kittens::fp8_value<T>) return kittens::arch::encode_fp8<T>(v);
    else
#endif
    if constexpr (std::is_same_v<T,kittens::half>) return std::bit_cast<T>(test::fp16_reference_bits(v));
    else if constexpr (std::is_same_v<T,kittens::bf16>) return test::quantize(v);
    else return v;
}

template<class A,class B>
void matrices(int m,int n,int k,int pad) {
    vector<A> left(m*k+pad);
    vector<B> right(k*n+pad);
    auto f=[](int r,int j) { return (r*3+j*5)%7-3; };
    auto g=[](int r,int j) { return (r+j*2)%5-2; };
    for (order op:{order::nt,order::nn,order::tn,order::tt}) {
        bool ta=op==order::tn || op==order::tt,tb=op==order::tt || op==order::nt;
        for (int i=0;i<m;++i)
            for (int j=0;j<k;++j) left[pad+(ta ? j*m+i : i*k+j)]=number<A>(f(i,j));
        for (int i=0;i<k;++i)
            for (int j=0;j<n;++j) right[pad+(tb ? j*k+i : i*n+j)]=number<B>(g(i,j));
        buffer<A> a(left);
        buffer<B> b(right);
        buffer<float> result(vector<float>(m*n+pad+1,-12345));
        view<A> x(a.ptr+pad,{ta ? k : m,ta ? m : k});
        view<B> y(b.ptr+pad,{tb ? n : k,tb ? k : n});
        view<float> z(result.ptr+pad,{m,n});
        if constexpr (sizeof(A)==2) gemm(x,y,z,op);
#ifdef KITTENS_GFX938
        else {
            buffer<float> scale(vector<float>{1.f});
            view<float> one(scale.ptr,{1});
            gemm_fp8(x,y,z,op,{one,one});
            test::finish();
        }
#endif
        auto out=result.read();
        expect(out.back()==-12345 && (!pad || out[pad-1]==-12345));
        // The input sequences repeat every seven rows and five columns.
        int ref[7][5]{};
        for (int i=0;i<7;++i)
            for (int j=0;j<5;++j)
                for (int h=0;h<k;++h) ref[i][j]+=f(i,h)*g(h,j);
        for (int i=0;i<m;++i)
            for (int j=0;j<n;++j) expect(out[pad+i*n+j]==float(ref[i%7][j%5]));
    }
    return;
}

template<class T>
void loss_case(int n) {
    buffer<T> x(vector<T>(2*n,number<T>(0)));
    buffer<float> l(2),s(2),w(vector<float>{1,1}),value(1),div(1);
    buffer<int64_t> t(vector<int64_t>{n-1,-100});
    view<T> a(x.ptr,{2,n});
    view<int64_t> ids(t.ptr,{2});
    view<float> y(l.ptr,{2}),lse(s.ptr,{2}),grad(w.ptr,{2}),v(value.ptr,{1}),d(div.ptr,{1});
    cross_entropy(a,ids,y,lse);
    detail::totals(y,ids,n,-100,v,d,true,{});
    detail::broadcast(v,d,grad,{});
    cross_entropy_backward(grad,a,ids,lse,a);
    auto b=x.read();
    expect(l.read()[1]==0 && std::abs(value.read()[0]-std::log(float(n)))<1.e-5f);
    expect(test::expand(b[n])==0 && test::expand(b[n-1])<0);
    return;
}

template<class T>
void masked(int n,options opt) {
    vector<T> h(4*n,number<T>(-INFINITY));
    h[0]=h[n]=number<T>(2);
    buffer<T> x(h);
    buffer<float> l(4),s(4),w(vector<float>(4,1));
    buffer<int> t(vector<int>{0,n-1,1,-100});
    view<T> a(x.ptr,{4,n});
    view<int> ids(t.ptr,{4});
    view<float> y(l.ptr,{4}),lse(s.ptr,{4}),grad(w.ptr,{4});
    cross_entropy(a,ids,y,lse,opt);
    cross_entropy_backward(grad,a,ids,lse,a,opt);
    auto loss=l.read(),logs=s.read();
    expect(logs[0]==2 && logs[1]==2 && logs[2]==-INFINITY && logs[3]==-INFINITY);
    expect(loss[0]==(opt.smoothing ? INFINITY : 4*opt.z_loss));
    expect(loss[1]==INFINITY && loss[2]==INFINITY && loss[3]==0);
    auto dx=x.read();
    for (int i=0;i<4*n;++i) {
        float ref=i<2*n && i%n==0 ? 1+4*opt.z_loss : 0;
        if (i<3*n) ref-=opt.smoothing/n;
        if (!i || i==2*n-1 || i==2*n+1) ref-=1-opt.smoothing;
        expect(std::abs(test::expand(dx[i])-ref)<.005f);
    }
    return;
}

template<class T>
void entropy() {
    for (int n:{31,128,16385,32768}) {
        loss_case<T>(n);
        for (float eps:{0.f,.125f}) masked<T>(n,{-100,eps,.25f});
    }
    return;
}

template<class T>
void check() {
    entropy<T>();
    matrices<T,T>(1280,1280,128,0);
    matrices<T,T>(1280,512,256,0);
    matrices<T,T>(17,31,2048,17);
    matrices<T,T>(65,71,129,17);
    matrices<T,T>(16,32,2048,0);
    for (int n:{31,128}) {
        buffer<T> x(vector<T>(2*n,number<T>(1))),r(n),dx(2*n),b(n);
        view<T> a(x.ptr,{1,2*n}),y(r.ptr,{1,n}),g(dx.ptr,{1,2*n});
        for (auto kind:{activation::silu,activation::gelu,activation::tanh}) {
            glu(a,{},y,kind);
            glu_backward(y,a,{},g,{},kind);
            auto out=dx.read();
            expect(test::expand(out[0])>0 && test::expand(out[2*n-1])>0);
        }
        buffer<T> u(vector<T>(n,number<T>(2))),v(vector<T>(n,number<T>(1))),q(n),t(n);
        view<T> left(u.ptr,{1,n}),right(v.ptr,{1,n}),dg(q.ptr,{1,n}),du(t.ptr,{1,n});
        for (auto kind:{activation::silu,activation::gelu,activation::tanh}) {
            glu(left,right,y,kind);
            glu_backward(y,left,right,dg,du,kind);
            expect(test::expand(q.read()[0])>0 && test::expand(t.read().back())>0);
        }
        combine(left,right,y);
        combine(y,{},view<T>(b.ptr,{n}));
        expect(test::expand(b.read()[0])==3);
    }
#ifdef KITTENS_GFX938
    auto quant=[]<class F>() {
        buffer<T> x(vector<T>(128*128,number<T>(1)));
        buffer<F> l(128*128),r(128*128);
        buffer<float> a(128),b(128);
        view<T> v(x.ptr,{128,128});
        view<F> y(l.ptr,{128,128}),yt(r.ptr,{128,128});
        quantize_transpose_fp8(v,y,yt,{a.ptr,{128,1}},{b.ptr,{128,1}});
        expect(a.read()==b.read() && l.read()[1].bits==r.read()[128].bits);
        quantize_transpose_fp8(v,y,yt,{a.ptr,{1}},{b.ptr,{1}},scaling::tensor);
        expect(a.read()[0]>0 && a.read()[0]==b.read()[0]);
        view<T> tail(x.ptr+17,{17,33});
        quantize_transpose_fp8(tail,view<F>(l.ptr,{17,33}),view<F>(r.ptr,{33,17}),
                               {a.ptr,{1}},{b.ptr,{1}},scaling::tensor);
        expect(a.read()[0]==b.read()[0]);
        return;
    };
    quant.template operator()<kittens::bf8>();
    quant.template operator()<kittens::fp8e4m3>();
#endif
    return;
}
} // namespace

int main() {
    check<kittens::bf16>();
    check<kittens::half>();
    entropy<float>();
#ifdef KITTENS_GFX938
    using e4=kittens::fp8e4m3;
    using e5=kittens::bf8;
    auto test_pair=[]<class A,class B>() {
        matrices<A,B>(65,71,129,17);
        matrices<A,B>(64,64,256,0);
        matrices<A,B>(1280,1280,128,0);
        return;
    };
    test_pair.template operator()<e4,e4>();
    test_pair.template operator()<e4,e5>();
    test_pair.template operator()<e5,e4>();
    test_pair.template operator()<e5,e5>();
#endif
    test::finish();
    std::cout << "PASS training matrices, activations and cross entropy\n";
    return 0;
}
