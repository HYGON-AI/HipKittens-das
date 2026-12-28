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

int main() {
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
