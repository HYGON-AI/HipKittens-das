// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#endif
#include "tests/common/test.hpp"

namespace {
using namespace hk_mla;
using test::buffer;
using std::vector;
using kittens::half;
using kittens::bf16;

template<class T> void check(int h,int nk,int offset) {
    std::mt19937 gen(112+h);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    vector<T> q(offset+h*576),k(offset+nk*576);
    for (auto* x:{&q,&k}) for (auto& v:*x) v=T(dist(gen));
    buffer<T> dq(q),dk(k),out(h*512+offset+1);
    buffer<float> lse(h);
    buffer<int> cq(vector<int>{0,1}),ck(vector<int>{0,nk}),ids(vector<int>{0}),len(vector<int>{nk});
    view<T> a{dq.ptr+offset,{1,1,h,576}},b{dk.ptr+offset,{1,nk,576}},z{out.ptr+offset,{1,1,h,512}};
    view<T> aq{dq.ptr+offset,{1,h,576}},bk{dk.ptr+offset,{nk,1,576}},oz{out.ptr+offset,{1,h,512}};
    view<int> table{ids.ptr,{1,1}},length{len.ptr,{1}},pq{cq.ptr,{2}},pk{ck.ptr,{2}};
    options opt;
    for (int path=0;path<4;++path) {
        opt.lse=path%2 ? view<float>{lse.ptr,{h,1}} : view<float>{lse.ptr,{1,h,1}};
        HK_CHECK(hipMemset(out.ptr,0xff,out.n*sizeof(T)));
        if (path==0) launch(a,b,z,opt);
        if (path==1) launch_varlen(aq,bk,oz,pq,pk,1,nk,opt);
        if (path==2) launch_paged(a,b,z,table,length,nk,opt);
        if (path==3) launch_paged_varlen(aq,b,oz,pq,table,length,1,nk,opt);
        test::finish();
        auto y=out.read();
        auto logs=lse.read();
        for (size_t i=0;i<out.n;++i) if (i<size_t(offset) || i==out.n-1)
            if (std::bit_cast<uint16_t>(y[i])!=65535) throw std::runtime_error("sentinel");
        double err=0,ref=0;
        for (int r=0;r<h;++r) {
            double sum=0;
            double row[512]{};
            for (int t=0;t<nk;++t) {
                double dot=0;
                for (int d=0;d<576;++d)
                    dot+=test::expand(q[offset+r*576+d])*test::expand(k[offset+t*576+d]);
                double w=std::exp(dot/24);
                for (int d=0;d<512;++d) row[d]+=w*test::expand(k[offset+t*576+d]);
                sum+=w;
            }
            if (!(std::abs(std::log(sum)-logs[r])<2e-5)) throw std::runtime_error("LSE");
            for (int d=0;d<512;++d) {
                double v=row[d]/sum,e=test::expand(y[offset+r*512+d])-v;
                err+=e*e;
                ref+=v*v;
            }
        }
        auto rel=std::sqrt(err/ref);
        std::cout<<"H="<<h<<" Nk="<<nk<<" path="<<path<<" offset="<<offset<<" rel="<<rel<<'\n';
        if (!(rel<(std::is_same_v<T,bf16> ? .009 : .002))) throw std::runtime_error("MLA accuracy");
    }
    bool caught=false;
    try { launch(a,b,{dq.ptr+offset,{1,1,h,512}}); }
    catch (const std::invalid_argument&) { caught=true; }
    if (!caught) throw std::runtime_error("overlap");
    return;
}

#ifdef KITTENS_GFX938
void compressed() {
    using E=kittens::fp8e4m3;
    buffer<E> q(vector<E>(16*576,E{0})),kv(vector<E>(513*576,E{0x38}));
    buffer<float> s(vector<float>{.5f});
    buffer<half> y(16*512);
    view<float> one{s.ptr,{1}};
    launch_fp8(view<E>{q.ptr,{1,1,16,576}},view<E>{kv.ptr,{1,513,1,576}},
               view<half>{y.ptr,{1,1,16,512}},scales{one,one});
    for (auto x:y.read()) if (test::expand(x)!=.5f) throw std::runtime_error("FP8 value scale");
    return;
}
#endif
} // namespace

namespace {
template<class T> void capacity(int cap,int bound) {
    constexpr int h=16,n=512;
    buffer<T> q(vector<T>(size_t(cap)*h*576,T(0.f))),kv(vector<T>(3*n*576,T(2.f)));
    buffer<int> cq(vector<int>{0,1,2}),ck(vector<int>{0,n,2*n});
    buffer<int> pages(vector<int>{0,1}),lengths(vector<int>{n,n});
    view<T> a{q.ptr,{cap,h,576}},b{kv.ptr,{3*n,576}},pool{kv.ptr,{3,n,576}};
    view<int> pq{cq.ptr,{3}},pk{ck.ptr,{3}};
    for (bool paged:{false,true}) {
        buffer<T> out(vector<T>(size_t(cap)*h*512,T(-7.f)));
        buffer<float> logs(vector<float>(cap*h,-9.f));
        options opt;
        opt.lse={logs.ptr,{h,cap}};
        view<T> y{out.ptr,{cap,h,512}};
        if (paged) launch_paged_varlen(a,pool,y,pq,{pages.ptr,{2,1}},
                                      {lengths.ptr,{2}},bound,n,opt);
        else launch_varlen(a,b,y,pq,pk,bound,n,opt);
        test::finish();
        auto result=out.read();
        auto l=logs.read();
        for (size_t i=0;i<result.size();++i)
            if (float(result[i])!=(i<2*h*512 ? 2.f : -7.f)) throw std::runtime_error("output capacity");
        for (int i=0;i<h*cap;++i)
            if (!(std::abs(l[i]-(i%cap<2 ? std::log(float(n)) : -9.f))<=1.e-5f))
                throw std::runtime_error("LSE capacity");
    }
}

void extremes() {
    vector<bf16> q(576,bf16(0.f)),kv(2*576,bf16(0.f));
    q[512]=bf16(1024.f);
    kv[512]=bf16(-1024.f);
    kv[576]=bf16(3.f);
    buffer<bf16> a(q),b(kv),o(512);
    buffer<float> l(1);
    for (float scale:{90.f/1048576.f,1.e34f}) for (int n:{1,2}) {
        options opt;
        opt.scale=scale;
        opt.lse={l.ptr,{1,1,1}};
        launch(view<bf16>{a.ptr,{1,1,1,576}},view<bf16>{b.ptr,{1,n,576}},
               view<bf16>{o.ptr,{1,1,1,512}},opt);
        test::finish();
        float z=n==2 ? 0.f : scale>1 ? -INFINITY : -90.f;
        if (float(o.read()[0])!=(n==2 ? 3.f : 0.f) || l.read()[0]!=z)
            throw std::runtime_error("nonpositive score limit");
    }
}
} // namespace

int main() {
    capacity<bf16>(4096,1);
    capacity<half>(6,4);
    extremes();
    check<bf16>(16,513,0);
    check<half>(32,257,0);
    check<bf16>(33,31,0);
    check<half>(13,19,0);
    check<half>(3,71,17);
#ifdef KITTENS_GFX938
    compressed();
#endif
    std::cout<<"PASS MLA\n";
    return 0;
}
