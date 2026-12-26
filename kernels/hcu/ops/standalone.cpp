// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernels/hcu/rotary/kernel.cuh"
#include "kernels/hcu/softmax/kernel.cuh"
#include "kernels/hcu/layernorm/kernel.cuh"
#include "kernels/hcu/attn/kernel.cuh"
#include "tests/common/test.hpp"
#include <cstring>
#include <tuple>

namespace {
using namespace test;
using namespace hk_ops;
int passed=0, rejected=0;

template<class T>
T quant(float f) {
    if constexpr (std::is_same_v<T,bf16>) return quantize(f);
    else return std::bit_cast<T>(fp16_reference_bits(f));
}

template<class T>
void compare(const buffer<T>& output, int pad, const vector<double>& gold, bool exact=false) {
    auto y=output.read();
    for (size_t i=0; i<y.size(); ++i) {
        bool guard=i<size_t(pad) || i-pad>=gold.size();
        T target=quant<T>(guard ? -123.f : float(gold[i-pad]));
        if (std::bit_cast<uint16_t>(y[i])==std::bit_cast<uint16_t>(target)) continue;
        float value=expand(y[i]), ref=expand(target);
        if (!guard && !exact) {
            if (std::isnan(ref) && std::isnan(value)) continue;
            float tol=std::is_same_v<T,bf16> ? 0.009f : 0.0012f;
            if (std::abs(value-ref)<=1e-5f+tol*std::abs(ref)) continue;
        }
        std::cerr<<"index="<<i<<" expected="<<ref<<" got="<<value<<"\n";
        throw std::runtime_error("output or sentinel mismatch");
    }
    return;
}

template<class T>
void check(int d, int pad, hipStream_t st) {
    using V=tensor<T>;
    constexpr int rows=17;
    int n=rows*d;
    vector<T> data(n),res(n),w(d),b(d);
    vector<double> gold(n),added(n);
    for (int i=0; i<n; ++i) {
        data[i]=quant<T>(i<d ? 2.f : (i%47-23)*0.125f);
        res[i]=quant<T>((i%13-6)*0.03f);
        added[i]=expand(quant<T>(expand(data[i])+expand(res[i])));
    }
    for (int i=0; i<d; ++i) {
        w[i]=quant<T>(1+i%5*0.125f);
        b[i]=quant<T>(i%3*0.125f);
    }
    vector<T> blank(n+pad+17,quant<T>(-123));
    std::fill_n(blank.begin()+pad,n,quant<T>(NAN));
    buffer<T> x(data),r(res),weight(w),bias(b);
    V a{x.ptr,{rows,d}}, skip{r.ptr,{rows,d}}, scale{weight.ptr,{d}}, shift{bias.ptr,{d}};
    for (bool center : {false,true}) for (int mode=0; mode<3; ++mode) {
        buffer<T> y(blank), z(blank);
        V out{y.ptr+pad,{rows,d}}, sum{z.ptr+pad,{rows,d}};
        V residual=mode ? skip : V{}, saved=mode==2 ? sum : V{};
        constexpr float eps=0.0001f;
        if (center) layernorm::launch(a,scale,shift,out,eps,residual,saved,st);
        else rmsnorm::launch(a,scale,out,eps,residual,saved,st);
        HK_CHECK(hipStreamSynchronize(st));
        for (int j=0; j<n; j+=d) {
            double mean=0, var=0;
            for (int i=j; i<j+d; ++i) {
                gold[i]=mode ? added[i] : expand(data[i]);
                if (center) mean+=gold[i]/d;
            }
            for (int i=j; i<j+d; ++i) {
                gold[i]-=mean;
                var+=gold[i]*gold[i]/d;
            }
            for (int i=0; i<d; ++i)
                gold[j+i]=gold[j+i]/std::sqrt(var+eps)*expand(w[i])+(center?expand(b[i]):0.f);
        }
        compare(y,pad,gold);
        if (mode==2) compare(z,pad,added,true);
        ++passed;
    }
    if (d<=4096) {
        buffer<T> y(blank);
        softmax::launch(a,V{y.ptr+pad,{rows,d}},st);
        HK_CHECK(hipStreamSynchronize(st));
        for (int j=0; j<n; j+=d) {
            double total=0;
            for (int i=j; i<j+d; ++i) total+=(gold[i]=std::exp(double(expand(data[i]))));
            for (int i=j; i<j+d; ++i) gold[i]/=total;
        }
        compare(y,pad,gold);
        ++passed;
    }
    if (d<=256) for (int h : {d/2,d/2-3}) {
        buffer<T> y(blank);
        V table{r.ptr,{rows,h}};
        rotary::launch(V{x.ptr,{1,1,rows,d}},table,table,V{y.ptr+pad,{1,1,rows,d}},st);
        HK_CHECK(hipStreamSynchronize(st));
        for (int i=0; i<n; ++i) {
            int k=i%d;
            double x0=expand(data[i]), coeff=expand(res[(i/d)*h+k%h]);
            gold[i]=k<h ? x0*coeff-expand(data[i+h])*coeff :
                    k<2*h ? x0*coeff+expand(data[i-h])*coeff : x0;
        }
        compare(y,pad,gold,true);
        ++passed;
    }
    return;
}

// Uniform logits give an analytic reference for every prefix, including
// negative offsets. Values encode both the KV head and feature coordinate.
template<class T>
void check_attention(int d, int pad, int hk, bool causal, int offset, hipStream_t st,
                     int n=17, int m=37, int h=4, int extra=0, bool graph=false) {
    const int out_pad=pad+extra;
    const int size=n*h*d;
    vector<T> x(size+2*pad,quant<T>(0)), data(m*hk*d+2*pad,quant<T>(0));
    vector<T> blank(size+2*out_pad,quant<T>(-123));
    vector<float> logs(n*h+2*pad,-123);
    for (int i=0; i<m*hk*d; ++i) data[pad+i]=quant<T>(float(i%(hk*d)%127)/128);
    for (int i=0; i<size; ++i) blank[out_pad+i]=quant<T>(NAN);
    for (int i=0; i<n*h; ++i) logs[pad+i]=NAN;
    buffer<T> a(x), b(data), y(blank);
    buffer<float> l(logs);
    tensor<T> q{a.ptr+pad,{1,n,h,d}}, k{b.ptr+pad,{1,m,hk,d}}, o{y.ptr+out_pad,{1,n,h,d}};
    tensor<float> z=pad==17 ? tensor<float>{l.ptr+pad,{1,h,1,n}} : tensor<float>{l.ptr+pad,{1,h,n}};
    vector<double> gold(size);
    for (int i=0; i<n; ++i) {
        int count=causal ? int(std::clamp<int64_t>(int64_t(i)+offset+1,0,m)) : m;
        for (int j=0; j<h; ++j) {
            logs[pad+j*n+i]=count ? std::log(float(count)) : -INFINITY;
            for (int f=0; f<d; ++f)
                gold[(i*h+j)*d+f]=count ? expand(data[pad+(j/(h/hk))*d+f]) : 0;
        }
    }
    attention::launch(q,k,k,o,causal,offset,std::nullopt,z,st);
    HK_CHECK(hipStreamSynchronize(st));
    compare(y,out_pad,gold,true);
    auto actual=l.read();
    for (size_t i=0; i<logs.size(); ++i)
        if (actual[i]!=logs[i] && !(std::isfinite(logs[i]) && std::abs(actual[i]-logs[i])<1e-5f))
            throw std::runtime_error("attention LSE or guard mismatch");
    if (graph) {
        hipGraph_t g;
        hipGraphExec_t exec;
        HK_CHECK(hipStreamBeginCapture(st,hipStreamCaptureModeGlobal));
        attention::launch(q,k,k,o,causal,offset,std::nullopt,z,st);
        HK_CHECK(hipStreamEndCapture(st,&g));
        size_t nodes=0;
        HK_CHECK(hipGraphGetNodes(g,nullptr,&nodes));
        if (nodes!=1) throw std::runtime_error("expected one attention node");
        HK_CHECK(hipGraphInstantiate(&exec,g,nullptr,nullptr,0));
        auto expected=y.read();
        for (int i=0; i<10; ++i) {
            HK_CHECK(hipMemsetAsync(o.data(),0xff,o.bytes(),st));
            HK_CHECK(hipMemsetAsync(z.data(),0xff,z.bytes(),st));
            HK_CHECK(hipGraphLaunch(exec,st));
            HK_CHECK(hipStreamSynchronize(st));
            if (std::memcmp(y.read().data(),expected.data(),y.n*sizeof(T)) ||
                std::memcmp(l.read().data(),actual.data(),l.n*sizeof(float)))
                throw std::runtime_error("attention graph replay mismatch");
        }
        HK_CHECK(hipGraphExecDestroy(exec));
        HK_CHECK(hipGraphDestroy(g));
        std::cout<<"PASS attention graph D="<<d<<" Nq="<<n<<" Nkv="<<m
                 <<" nodes="<<nodes<<" replays=10\n";
    }
    ++passed;
    return;
}

template<class T>
void long_attention(hipStream_t st) {
    // Four specializations, including odd group ratio, empty prefixes and KV tails.
    check_attention<T>(64,24,2,true,-13,st,129,1025,6,0,true);
    check_attention<T>(128,24,1,true,1536,st,513,2049,4,0,true);
    check_attention<T>(128,24,2,true,0,st,129,1025,4,0,true);
    check_attention<T>(256,24,1,false,0,st,65,1031,4,0,true);
    check_attention<T>(256,24,1,true,INT_MIN,st,65,1024);
    for (int extra : {2,17})
        check_attention<T>(128,24,1,true,INT_MAX,st,513,1025,4,extra);
    return;
}

template<class T>
void invalid() {
    using V=tensor<T>;
    vector<T> guard(512,quant<T>(-123));
    buffer<T> dst(guard), input(guard);
    V x{input.ptr,{2,128}}, y{dst.ptr+17,{2,128}}, w{input.ptr,{128}};
    auto reject=[&](auto f) {
        bool caught=false;
        try { f(); } catch (const std::invalid_argument&) { caught=true; }
        if (!caught || std::memcmp(guard.data(),dst.read().data(),guard.size()*sizeof(T)) ||
            std::memcmp(guard.data(),input.read().data(),guard.size()*sizeof(T)))
            throw std::runtime_error("invalid input accepted or storage modified");
        ++rejected;
        return;
    };
    reject([&]{ softmax::launch(x,V{}); });
    reject([&]{ softmax::launch(x,x); });
    reject([&]{ softmax::launch(x,V{input.ptr+1,{2,128}}); });
    reject([&]{ softmax::launch(x,V{dst.ptr,{128,2}}); });
    reject([&]{ softmax::launch(x,V{nullptr,{2,128}}); });
    reject([&]{ (void)V{dst.ptr,{0,16}}; });
    reject([&]{ (void)V{dst.ptr,{2,128},{129,1}}; });
    reject([&]{ rmsnorm::launch(x,w,y,0); });
    reject([&]{ rmsnorm::launch(x,w,y,NAN); });
    reject([&]{ rmsnorm::launch(x,w,y,1e-5f,V{},y); });
    reject([&]{ layernorm::launch(x,w,w,y,1e-5f,x,V{dst.ptr+18,{2,128}}); });
    reject([&]{ rotary::launch(x,w,w,y); });
    V q{input.ptr,{1,2,4,32}}, o{dst.ptr,{1,2,4,32}}, k{input.ptr,{1,2,3,32}};
    reject([&]{ attention::launch(q,k,k,o); });
    reject([&]{ attention::launch(q,q,q,q); });
    reject([&]{ attention::launch(q,q,q,V{input.ptr+1,{1,2,4,32}}); });
    reject([&]{ attention::launch(q,q,q,o,false,1); });
    reject([&]{ attention::launch(q,q,q,o,true,INT_MIN,NAN); });
    reject([&]{ attention::launch(q,q,q,o,true,INT_MAX,INFINITY); });
    for (auto ptr : {dst.ptr,input.ptr,input.ptr+1})
        reject([&]{ attention::launch(q,q,q,o,false,0,1.f,{reinterpret_cast<float*>(ptr),{1,4,2}}); });
    reject([&]{ attention::launch(q,q,q,o,true,0,1.f,{reinterpret_cast<float*>(dst.ptr+256),{1,2,4}}); });
    return;
}
template<class T>
void windows(hipStream_t st) {
    using namespace hk_ops::attention;
    constexpr int n=64, d=64;
    buffer<T> a(vector<T>(n*d,quant<T>(0))), y(vector<T>(n*d,quant<T>(NAN)));
    buffer<float> l(n);
    tensor<T> x{a.ptr,{1,n,1,d}}, out{y.ptr,{1,n,1,d}};
    tensor<float> z{l.ptr,{1,1,n}};
    auto check_rows=[&](bool upper) {
        HK_CHECK(hipStreamSynchronize(st));
        auto values=l.read();
        for (int i=0; i<n; ++i) {
            float ref=std::log(float(upper?n-i:n));
            if (!(std::abs(values[i]-ref)<3e-4f)) throw std::runtime_error("window diagonal");
        }
        ++passed;
    };
    launch(x,x,x,out,window{600'000'000,0},false,600'000'000,std::nullopt,z,st);
    check_rows(true);
    launch(x,x,x,out,window{INT_MAX,INT_MAX},false,0,std::nullopt,z,st);
    check_rows(false);
    tensor<T> q{a.ptr,{n,1,d}}, o{y.ptr,{n,1,d}};
    tensor<float> ls{l.ptr,{1,n}};
    buffer<int32_t> cs(vector<int32_t>{0,0,n}), zeros(vector<int32_t>{0,0,0});
    prefix_view c{cs.ptr,3}, empty{zeros.ptr,3};
    launch_varlen(q,q,q,o,c,c,n,n,false,{},std::nullopt,ls,st);
    check_rows(false);
    kv_view<T> nil{nullptr,0,1,d};
    launch_varlen(q,nil,nil,o,c,empty,n,0,true,{},std::nullopt,ls,st);
    HK_CHECK(hipStreamSynchronize(st));
    for (auto v : y.read()) if (expand(v)!=0) throw std::runtime_error("empty KV output");
    for (auto v : l.read()) if (v!=-INFINITY) throw std::runtime_error("empty KV LSE");
    ++passed;
    auto reject=[&](auto fn) {
        try { fn(); } catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("accepted invalid packed attention");
    };
    reject([&]{ launch_varlen(q,q,q,o,c,c,0,n); });
    reject([&]{ launch_varlen(q,q,q,o,c,{cs.ptr,2},n,n); });
    reject([&]{ launch_varlen(q,q,q,o,c,{nullptr,3},n,n); });
    reject([&]{ launch_varlen(q,q,q,o,c,{reinterpret_cast<int32_t*>(y.ptr),3},n,n); });
    reject([&]{ launch_varlen(q,q,q,o,c,{reinterpret_cast<int32_t*>(l.ptr),3},n,n,false,{},1.f,ls); });
    reject([&]{ launch_varlen(q,q,q,o,c,c,n,n,false,{},1.f,z); });
    reject([&]{ launch_varlen(q,nil,q,o,c,c,n,n); });
    reject([&]{ (void)kv_view<T>{nullptr,1,1,d}; });
}

template<class T>
void paged_attention(hipStream_t st) {
    using namespace hk_ops::attention;
    constexpr int d=128, h=4, n=3, page=16, pages=128;
    buffer<T> a(vector<T>(2*n*h*d,quant<T>(0))), y(vector<T>(2*n*h*d,quant<T>(NAN)));
    buffer<T> kv(vector<T>(pages*page*d,quant<T>(1)));
    buffer<float> l(2*n*h);
    // Shared pages and a sliced table with no padding after the last row.
    vector<int32_t> ids(pages*2+3,-1);
    for (int i=0; i<pages; ++i) ids[i]=ids[i+pages+3]=pages-1-i;
    buffer<int32_t> tab(ids), len(vector<int32_t>{2048,2031}), cs(vector<int32_t>{0,n,2*n});
    tensor<T> x{a.ptr,{2,n,h,d}}, out{y.ptr,{2,n,h,d}}, cache{kv.ptr,{pages,page,1,d}};
    tensor<float> ls{l.ptr,{2,h,n}};
    table_view t{tab.ptr,2,pages,pages+3};
    lengths_view lengths{len.ptr,2};
    for (int left : {31,-1}) {
        launch_paged(x,cache,cache,out,t,lengths,2048,true,{left,0},std::nullopt,ls,st);
        HK_CHECK(hipStreamSynchronize(st));
        for (auto val : y.read()) if (expand(val)!=1) throw std::runtime_error("paged output");
        auto z=l.read();
        for (int i=0; i<2*h*n; ++i) {
            int count=left<0 ? (i<h*n ? 2048 : 2031)-n+i%n+1 : left+1;
            if (!(std::abs(z[i]-std::log(float(count)))<3e-4f)) throw std::runtime_error("paged LSE");
        }
        ++passed;
    }
    tensor<T> q{a.ptr,{2*n,h,d}}, o{y.ptr,{2*n,h,d}};
    cache_view<T> empty{nullptr,0,1,d};
    launch_paged_varlen(q,empty,empty,o,{cs.ptr,3},{nullptr,2,0,0},lengths,n,0,
                        false,{},std::nullopt,{l.ptr,{h,2*n}},st);
    HK_CHECK(hipStreamSynchronize(st));
    for (auto val : y.read()) if (expand(val)!=0) throw std::runtime_error("empty cache output");
    for (auto val : l.read()) if (val!=-INFINITY) throw std::runtime_error("empty cache LSE");
    ++passed;
    auto reject=[&](table_view bad, lengths_view sizes, tensor<float> z) {
        try { launch_paged(x,cache,cache,out,bad,sizes,2048,false,{},1.f,z,st); }
        catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("accepted invalid paged attention");
    };
    reject({tab.ptr,2,pages-1,pages},lengths,ls);
    reject({tab.ptr,2,pages,pages-1},lengths,ls);
    reject({tab.ptr,2,pages,INT64_MAX},lengths,ls);
    reject(t,{len.ptr,1},ls);
    reject(t,{reinterpret_cast<int32_t*>(y.ptr),2},ls);
    reject(t,lengths,{l.ptr,{h,2*n}});
}

template<class T>
void decode_attention(hipStream_t st) {
    using namespace hk_ops::attention;
    constexpr int h=4;
    buffer<int32_t> cq(vector<int32_t>{0,1,1});
    constexpr int cases[][4] = {{1,32,2051,1025}, {8,32,2051,1025},
                                {17,32,2051,1025}, {16,64,129,125}};
    for (const auto& [page,d,n,valid] : cases) {
        buffer<T> a(vector<T>(2*h*d,quant<T>(0))), y(vector<T>(2*h*d,quant<T>(NAN)));
        buffer<float> l(2*h);
        buffer<int32_t> len(vector<int32_t>{n,0});
        int pages=(n+page-1)/page;
        // Written tokens are finite. Only unused tail slots and the spare page are NaN.
        vector<T> pool((pages+1)*page*d,quant<T>(NAN));
        std::fill_n(pool.begin(),(n-valid)*d,quant<T>(-50));
        std::fill(pool.begin()+(n-valid)*d,pool.begin()+n*d,quant<T>(1));
        buffer<T> kv(pool);
        vector<int32_t> ids(2*pages,-1);
        for (int i=0; i<pages; ++i) ids[i]=i;
        buffer<int32_t> tab(ids);
        cache_view<T> cache{kv.ptr,pages+1,page,1,d};
        table_view table{tab.ptr,2,pages,pages};
        tensor<T> x{a.ptr,{2,1,h,d}}, o{y.ptr,{2,1,h,d}};
        auto check=[&](int rows) {
            HK_CHECK(hipStreamSynchronize(st));
            auto values=y.read();
            auto logs=l.read();
            for (int i=0; i<rows*h*d; ++i)
                if (expand(values[i])!=(i<h*d ? 1 : 0)) throw std::runtime_error("decode output");
            for (int i=0; i<h; ++i) {
                if (!(std::abs(logs[i]-std::log(float(valid)))<3e-4f))
                    throw std::runtime_error("decode window LSE");
                if (rows==2 && logs[h+i]!=-INFINITY) throw std::runtime_error("decode empty LSE");
            }
        };
        launch_paged(x,cache,cache,o,table,{len.ptr,2},n,true,{valid-1,0},std::nullopt,
                     {l.ptr,{2,h,1}},st);
        check(2);
        ++passed;
        tensor<T> q{a.ptr,{1,h,d}}, out{y.ptr,{1,h,d}};
        launch_paged_varlen(q,cache,cache,out,{cq.ptr,3},table,{len.ptr,2},1,n,true,
                            {valid-1,0},std::nullopt,{l.ptr,{h,1}},st);
        check(1);
        ++passed;
        try { launch_paged(x,cache,cache,o,table,{len.ptr,2},pages*page+1); }
        catch (const std::invalid_argument&) { ++rejected; continue; }
        throw std::runtime_error("accepted undersized decode table");
    }
}

#ifdef KITTENS_GFX938
void ocp_attention(hipStream_t st);
#endif
} // namespace

int main() try {
    hipStream_t st;
    HK_CHECK(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
    for (int pad : {24,17}) for (int d : {16,64,128,256,512,1024,2048,4096,8192}) {
        check<bf16>(d,pad,pad==17 ? st : nullptr);
        check<half>(d,pad,pad==17 ? st : nullptr);
    }
    for (int d : {32,64,128,256}) for (int pad : {24,17})
        for (auto [heads,causal,offset] : {std::tuple{4,false,0},{2,true,0},{1,true,20},
                                           {1,true,-5},{2,true,INT_MIN},{4,true,INT_MAX}}) {
            check_attention<bf16>(d,pad,heads,causal,offset,st);
            check_attention<half>(d,pad,heads,causal,offset,st);
        }
    long_attention<bf16>(st);
    long_attention<half>(st);
    invalid<bf16>();
    invalid<half>();
    windows<bf16>(st);
    windows<half>(st);
    paged_attention<bf16>(st);
    paged_attention<half>(st);
    decode_attention<bf16>(st);
    decode_attention<half>(st);
#ifdef KITTENS_GFX938
    ocp_attention(st);
#endif
    HK_CHECK(hipStreamDestroy(st));
    std::cout<<"PASS ops="<<passed<<" rejected="<<rejected<<"\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}

#ifdef KITTENS_GFX938
#include "kernels/hcu/attn/fp8.cuh"
#endif

namespace {
#ifdef KITTENS_GFX938
void ocp_attention(hipStream_t st) {
    using namespace hk_ops::attention;
    using A=kittens::fp8e4m3;
    using E=kittens::fp8e5m2;
    constexpr int b=2, m=4, h=4, d=64, n=1024;
    buffer<A> q(vector<A>(b*m*h*d,A{})), v(vector<A>(b*n*d,A{0x38}));
    buffer<E> k(vector<E>(b*n*d,E{}));
    buffer<float> one(vector<float>{1}), logs(b*m*h);
    buffer<int> cq(vector<int>{0,m,b*m}), ck(vector<int>{0,n,b*n}), lengths(vector<int>{n,n/2});
    vector<int> ids(b*n/16);
    for (size_t i=0;i<ids.size();i++) ids[i]=int(i);
    buffer<int> pages(ids);
    buffer<bf16> o(b*m*h*d);
    descale_view unit{one.ptr,1};
    fp8_scales s{unit,unit,unit};
    fp8_view x{q.ptr,{b,m,h,d}}, y{o.ptr,{b,m,h,d}}, k4{k.ptr,{b,n,1,d}}, v4{v.ptr,{b,n,1,d}};
    fp8_view z{q.ptr,{b*m,h,d}}, t{o.ptr,{b*m,h,d}};
    fp8_view kp{k.ptr,{b*n/16,16,1,d}}, vp{v.ptr,{b*n/16,16,1,d}};
    table_view table{pages.ptr,b,n/16,n/16};
    tensor<float> dense{logs.ptr,{b,h,m}}, packed{logs.ptr,{h,b*m}};
    auto verify=[&](bool paged,bool var) {
        HK_CHECK(hipStreamSynchronize(st));
        for (auto f:o.read()) if (expand(f)!=1.f) throw std::runtime_error("FP8 output");
        auto a=logs.read();
        for (int i=0;i<b*h*m;i++) {
            int batch=var ? (i/m)%b : i/(h*m);
            float ref=std::log(float(paged && batch ? n/2 : n));
            if (!(std::abs(a[i]-ref)<3e-4f)) throw std::runtime_error("FP8 LSE");
        }
        ++passed;
        return;
    };
    launch_fp8(x,k4,v4,y,s,false,0,{},std::nullopt,dense,st);
    verify(false,false);
    launch_varlen_fp8(z,{k.ptr,{b*n,1,d}},{v.ptr,{b*n,1,d}},t,{cq.ptr,3},{ck.ptr,3},
                      m,n,s,false,{},std::nullopt,packed,st);
    verify(false,true);
    launch_paged_fp8(x,kp,vp,y,table,{lengths.ptr,b},n,s,false,{},std::nullopt,dense,st);
    verify(true,false);
    launch_paged_varlen_fp8(z,kp,vp,t,{cq.ptr,3},table,{lengths.ptr,b},m,n,s,false,{},std::nullopt,packed,st);
    verify(true,true);
    for (descale_view bad : {descale_view{},descale_view{one.ptr,3},descale_view{logs.ptr,1}}) {
        try { launch_fp8(x,k4,v4,y,{bad,unit,unit},false,0,{},std::nullopt,dense,st); }
        catch (const std::invalid_argument&) { ++rejected; continue; }
        throw std::runtime_error("accepted invalid FP8 descale");
    }
    return;
}
#endif
} // namespace
