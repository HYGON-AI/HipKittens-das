// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#ifdef KITTENS_GFX938
#include "fp8.cuh"
#include "v40.cuh"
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
    buffer<int> prefix(vector<int>{0,1}),page(vector<int>{0}),last(vector<int>{513});
    buffer<int> info(vector<int>{0,-1,0,1,0,1,0,0});
    view<int> ind{prefix.ptr,{2}},ix{page.ptr,{1}},tail{last.ptr,{1}};
    view<E> a{q.ptr,{1,16,576}},b{kv.ptr,{1,513,576}};
    view<half> o{y.ptr,{1,16,512}};
    launch_paged_csr_fp8(a,b,o,ind,ind,ix,tail,1);
    for (auto x:y.read()) if (test::expand(x)!=1.f) throw std::runtime_error("implicit scale");
    HK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(half)));
    launch_work_v32_fp8(a,b,o,ix,tail,ind,{info.ptr,{8}});
    for (auto x:y.read()) if (test::expand(x)!=1.f) throw std::runtime_error("FP8 work");
    return;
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

template<class T> void external() {
    constexpr int h=16,p=64,s=3;
    constexpr int n=2*h;
    buffer<T> q(vector<T>(n*576,T(0.f))),kv(vector<T>(p*3*576,T(2.f))),o(n*512);
    buffer<int> qo(vector<int>{0,2}),ki(vector<int>{0,3}),pages(vector<int>{2,0,2});
    buffer<int> lens(vector<int>{1}),wi(vector<int>{0,0,2});
    buffer<int> work(vector<int>{0,0,0,2,0,2,1,0, 0,2,0,2,2,3,0,0});
    buffer<int> red(vector<int>{0,2}),map(vector<int>{0,2});
    buffer<float> l(n),split(4*h*512),logs(4*h);
    size_t capacity=split_workspace_floats(2,h,s);
    buffer<float> ws(vector<float>(capacity+2,-17.f));
    view<T> a{q.ptr,{2,h,576}},b{kv.ptr,{3,p,576}},out{o.ptr,{2,h,512}};
    view<int> ids{pages.ptr,{3}},last{lens.ptr,{1}};
    options opt;
    opt.causal=true;
    opt.lse_order=lse_layout::token_major;
    opt.lse={l.ptr,{2,h}};
    opt.workspace={ws.ptr+1,{int64_t(capacity)}};
    opt.num_kv_splits=100; // Explicitly capped to the caller's three slices.
    HK_CHECK(hipStreamCreateWithFlags(&opt.stream,hipStreamNonBlocking));
    auto run=[&]() {
        launch_paged_csr(a,b,out,{qo.ptr,{2}},{ki.ptr,{2}},ids,last,2,-1,opt);
        return;
    };
    run();
    test::finish();
    auto reference=o.read();
    auto reference_lse=l.read();
    auto check=[&](bool replay=true) {
        auto y=o.read();
        auto z=l.read();
        for (int i=0;i<n;++i) {
            if (!(std::abs(z[i]-std::log(float(128+i/h)))<=1.e-5f) ||
                (replay && z[i]!=reference_lse[i])) {
                std::cerr<<"row="<<i<<" replay="<<replay<<" z="<<z[i]<<" ref="<<reference_lse[i]<<'\n';
                throw std::runtime_error("CSR LSE");
            }
            for (int j=0;j<512;++j)
                if (float(y[512*i+j])!=2.f || float(reference[512*i+j])!=2.f)
                    throw std::runtime_error("CSR output");
        }
        return;
    };
    check();
    opt.trusted_device_pointers=true;
    hipGraph_t graph;
    hipGraphExec_t exec;
    HK_CHECK(hipStreamBeginCapture(opt.stream,hipStreamCaptureModeThreadLocal));
    run();
    HK_CHECK(hipStreamEndCapture(opt.stream,&graph));
    size_t nodes=0;
    HK_CHECK(hipGraphGetNodes(graph,nullptr,&nodes));
    if (nodes!=2) throw std::runtime_error("expected split and join");
    HK_CHECK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for (int j=0;j<3;++j) {
        HK_CHECK(hipMemsetAsync(o.ptr,0xff,o.n*sizeof(T),opt.stream));
        HK_CHECK(hipGraphLaunch(exec,opt.stream));
        test::finish();
        check();
    }
    HK_CHECK(hipGraphExecDestroy(exec));
    HK_CHECK(hipGraphDestroy(graph));
    auto values=ws.read();
    if (values.front()!=-17.f || values.back()!=-17.f || values[1+capacity-1]==-17.f)
        throw std::runtime_error("workspace bounds");
    opt.workspace={};
    opt.num_kv_splits=0;
    view<float> so{split.ptr,{2,2*h,512}},sl{logs.ptr,{2,2,h,1}};
    HK_CHECK(hipMemsetAsync(o.ptr,0xff,o.n*sizeof(T),opt.stream));
    launch_work_v32(a,b,out,ids,last,{wi.ptr,{3}},{work.ptr,{2,8}},so,sl,opt);
    reduce_work_splits(so,sl,out,{red.ptr,{2}},{map.ptr,{1,2}},{map.ptr,{2}},opt);
    test::finish();
    check(false);
    launch_work_v32(a,b,out,ids,last,{wi.ptr,{1}},{nullptr,{0,8}},so,sl,opt);
    test::finish();
    check(false);
    vector<float> src(4*h*512,2.f);
    std::fill(src.begin()+2*h*512,src.end(),6.f);
    buffer<float> v(src),z(vector<float>(4*h,INFINITY));
    reduce_work_splits({v.ptr,{2,2,h,512}},{z.ptr,{2,2*h}},out,
                       {red.ptr,{2}},{map.ptr,{1,2}},{map.ptr,{2}},opt);
    test::finish();
    for (auto x:o.read()) if (float(x)!=4.f) throw std::runtime_error("infinite partial output");
    for (float x:l.read()) if (x!=INFINITY) throw std::runtime_error("infinite partial LSE");
    std::cout<<"PASS folded MTP, empty worker grid and infinite LSE\n";
    HK_CHECK(hipStreamDestroy(opt.stream));
    for (auto& device:hk_mla::detail::split_pool) for (auto& slot:device)
        if (slot.mem) throw std::runtime_error("unexpected internal allocation");
    std::cout<<"PASS external workspace slices=3 nodes="<<nodes<<" replay=3 pool_bytes=0\n";
    return;
}

#ifdef KITTENS_GFX938
// A uniform cache gives a closed-form reference for both value slices.
void v40() {
    using F=kittens::fp8e4m3;
    constexpr int h=32,n=32;
    buffer<unsigned char> q(vector<unsigned char>(512*h,0));
    buffer<bf16> qr(vector<bf16>(64*h,bf16(0.f))),kr(vector<bf16>(64*n,bf16(2.f))),out(h*512);
    buffer<int> ptr(vector<int>{0,1}),idx(vector<int>{0,1}),len(vector<int>{16}),end(vector<int>{0,2});
    buffer<int> work(vector<int>{0,0,0,1,0,1,16,0,0,1,0,1,1,2,0,0});
    buffer<float> sink(vector<float>(h,logf(float(n)))),lse(h),v(2*h*512),l(2*h);
    auto opt=defaults_v40();
    opt.lse={lse.ptr,{h,1}};
    opt.num_kv_splits=2;
    buffer<float> ws(split_workspace_floats(1,h,2));
    opt.workspace={ws.ptr,{int(split_workspace_floats(1,h,2))}};
    view<int> ids{idx.ptr,{2}},last{len.ptr,{1}},two{end.ptr,{2}},one{ptr.ptr,{2}};
    view<bf16> y{out.ptr,{1,h,512}},a{qr.ptr,{1,h,64}},b{kr.ptr,{2,16,64}};
    view<F> x{reinterpret_cast<F*>(q.ptr),{1,h,512}};
    view<float> s{sink.ptr,{h}};
    auto check=[&]() {
        test::finish();
        auto z=out.read();
        for (int i=0;i<h*512;++i)
            if (float(z[i])!=(i%512>=448 ? 1.f : i%512<32 ? 0.f : 0.5f))
                throw std::runtime_error("incorrect v4.0 value or sink");
        for (float u:lse.read()) if (!(fabsf(u-logf(2*n))<2e-6f))
            throw std::runtime_error("incorrect v4.0 LSE");
        HK_CHECK(hipMemset(out.ptr,255,sizeof(bf16)*h*512));
        HK_CHECK(hipMemset(lse.ptr,255,sizeof(float)*h));
    };
    for (int pad:{0,127,255}) {
        vector<unsigned char> raw(n*512,static_cast<unsigned char>(pad));
        for (int i=0;i<n;++i) {
            auto row=raw.data()+i*512;
            std::fill_n(row,448,0x38);
            std::fill_n(row+448,14,127);
            row[448]=0;
        }
        buffer<unsigned char> data(raw);
        view<F> k{reinterpret_cast<F*>(data.ptr),{2,16,1,512}};
        launch_paged_csr_v40(x,a,k,b,y,one,two,ids,last,1,-1,s,opt);
        check();
        auto direct=opt;
        direct.workspace={};
        direct.num_kv_splits=0;
        view<float> pv{v.ptr,{2,h,512}},pl{l.ptr,{2,h}};
        launch_work_v40(x,a,k,b,y,ids,last,two,{work.ptr,{2,8}},pv,pl,s,direct);
        reduce_work_splits(pv,pl,y,two,one,ids,direct);
        check();
    }
    std::cout<<"PASS v4.0 full value, scale zero, ignored padding and split sink\n";
    return;
}
#endif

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
    external<bf16>();
    external<half>();
    capacity<bf16>(4096,1);
    capacity<half>(6,4);
    extremes();
    check<bf16>(16,513,0);
    check<half>(32,257,0);
    check<bf16>(33,31,0);
    check<half>(13,19,0);
    check<half>(3,71,17);
#ifdef KITTENS_GFX938
    v40();
    compressed();
#endif
    std::cout<<"PASS MLA\n";
    return 0;
}
