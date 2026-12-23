// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "tests/common/test.hpp"
#include <cstring>

namespace {
using namespace test;
using hk_fp8::launch;

struct shape { int m,n,k,pad; };

template<class D> D rounded(float x) {
    if constexpr (std::is_same_v<D,half>) return std::bit_cast<half>(fp16_reference_bits(x));
    else if constexpr (std::is_same_v<D,bf16>) return quantize(x);
    else return x;
}

template<class D, class Submit>
void repeat_graph(buffer<D>& z, const vector<D>& initial, const vector<D>& result, Submit submit) {
    const auto bytes=result.size()*sizeof(D);
    auto repeat=[&]() {
        finish();
        if (std::memcmp(z.read().data(),result.data(),bytes)) throw std::runtime_error("repeat mismatch");
        return;
    };
    hipStream_t stream;
    HK_CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    for (int i=0; i<10; ++i) {
        HK_CHECK(hipMemcpy(z.ptr,initial.data(),bytes,hipMemcpyHostToDevice));
        submit(stream);
        repeat();
    }
    hipGraph_t graph;
    hipGraphExec_t exec;
    HK_CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));
    submit(stream);
    HK_CHECK(hipStreamEndCapture(stream,&graph));
    size_t nodes=0;
    HK_CHECK(hipGraphGetNodes(graph,nullptr,&nodes));
    if (nodes!=1) throw std::runtime_error("expected one captured node");
    HK_CHECK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for (int i=0; i<10; ++i) {
        HK_CHECK(hipMemcpy(z.ptr,initial.data(),bytes,hipMemcpyHostToDevice));
        HK_CHECK(hipGraphLaunch(exec,stream));
        repeat();
    }
    HK_CHECK(hipGraphExecDestroy(exec));
    HK_CHECK(hipGraphDestroy(graph));
    HK_CHECK(hipStreamDestroy(stream));
    return;
}

template<class A, class B, class D>
void check(shape size, bool rowwise) {
    const auto [m,n,k,pad]=size;
    // Separable, exactly representable dot products with asymmetric operands.
    // The reference costs O(M*N + (M+N)*K) even for the long-K cases.
    vector<A> a(m*k+17);
    vector<B> bt(n*k+17);
    vector<float> sa(rowwise ? m : 1), sb(rowwise ? n : 1);
    for (int u=0; u<m; ++u)
        for (int j=0; j<k; ++j)
            a[17+u*k+j]=arch::encode_fp8<A>(float((u%7-3)*(1+j%2)));
    for (int v=0; v<n; ++v)
        for (int j=0; j<k; ++j)
            bt[17+v*k+j]=arch::encode_fp8<B>(float((v%5+1)*(j%3 ? 1 : -1)));
    int dot=0;
    for (int j=0; j<k; ++j) dot+=(1+j%2)*(j%3 ? 1 : -1);
    for (size_t i=0; i<sa.size(); ++i) sa[i]=(i%17+1)*0.0131f;
    for (size_t j=0; j<sb.size(); ++j) sb[j]=(j%19+1)*-0.0193f;
    buffer<A> x(a);
    buffer<B> y(bt);
    buffer<float> left(sa),right(sb);
    vector<D> initial(m*n+pad+17,rounded<D>(-123));
    std::fill_n(initial.begin()+pad,m*n,rounded<D>(NAN));
    buffer<D> z(initial);
    auto submit=[&](hipStream_t st) {
        launch(x.matrix(m,k,17),y.matrix(n,k,17),z.matrix(m,n,pad),
               left.matrix(int(sa.size()),1),right.matrix(1,int(sb.size())),st);
        return;
    };
    submit(nullptr);
    finish();
    auto result=z.read();
    for (int i=0; i<m*n; ++i) {
        const int u=i/n, v=i%n;
        float expected=float((u%7-3)*(v%5+1)*dot)*sa[rowwise ? u : 0]*sb[rowwise ? v : 0];
        if (expand(result[pad+i])!=expand(rounded<D>(expected)))
            throw std::runtime_error("incorrect scaled result at "+std::to_string(i));
    }
    for (int i=0; i<pad+17; ++i)
        if (expand(result[i<pad ? i : m*n+i])!=-123.f) throw std::runtime_error("guard overwritten");

    if (m==64 && n==64 && k==32768) repeat_graph(z,initial,result,submit);
    return;
}

enum class mode { block, column, blocks, vectors };

template<class A, class B, class D>
void check_grouped(shape size, mode kind) {
    const auto [m,n,k,pad]=size;
    const int kg=1+(k-1)/128;
    const int rows=kind==mode::blocks ? 1+(m-1)/128 : m;
    const int cols=kind==mode::vectors ? n : 1+(n-1)/128;
    const bool column=kind==mode::column;
    buffer<A> x(vector<A>(m*k+pad,arch::encode_fp8<A>(1.f)));
    buffer<B> y(vector<B>(n*k+pad,arch::encode_fp8<B>(.5f)));
    vector<float> sa(rows*kg), sb(cols*kg);
    auto index=[&](int i, int g) { return column ? g*m+i : i*kg+g; };
    for (int i=0; i<rows; ++i)
        for (int g=0; g<kg; ++g) sa[index(i,g)]=float((i+g)%5-2)*.25f;
    for (int j=0; j<cols; ++j)
        for (int g=0; g<kg; ++g) sb[j*kg+g]=float((j+2*g)%7-3)*.25f;
    buffer<float> left(sa), right(sb);
    vector<D> initial(m*n+2*pad,rounded<D>(-123));
    std::fill_n(initial.begin()+pad,m*n,rounded<D>(NAN));
    buffer<D> z(initial);
    auto submit=[&](hipStream_t stream) {
        auto a=x.matrix(m,k,pad);
        auto bt=y.matrix(n,k,pad);
        auto out=z.matrix(m,n,pad);
        auto r=right.matrix(cols,kg);
        if (column)
            launch(a,bt,out,left.matrix(kg,m),r,hk_fp8::group_k::k128_col_a,stream);
        else if (k<=128)
            launch(a,bt,out,left.matrix(rows,kg),r,hk_fp8::group_k::k128,stream);
        else launch(a,bt,out,left.matrix(rows,kg),r,stream);
        return;
    };
    submit(nullptr);
    finish();
    auto result=z.read();
    for (int u=0; u<m; ++u)
        for (int v=0; v<n; ++v) {
            float expected=0;
            for (int g=0; g<kg; ++g) {
                const int i=kind==mode::blocks ? u/128 : u;
                const int j=kind==mode::vectors ? v : v/128;
                expected+=.5f*std::min(128,k-128*g)*sa[index(i,g)]*sb[j*kg+g];
            }
            if (expand(result[pad+u*n+v])!=expand(rounded<D>(expected)))
                throw std::runtime_error("incorrect grouped result");
        }
    for (int i=0; i<pad; ++i)
        if (expand(result[i])!=-123.f || expand(result[m*n+pad+i])!=-123.f)
            throw std::runtime_error("grouped guard overwritten");
    if (m==64 && n==64 && k==32768) repeat_graph(z,initial,result,submit);
    return;
}

constexpr shape grouped_cases[]={
    {1,1,1,17},{17,33,65,17},{64,64,64,17},{127,129,97,17},{256,128,384,17},
    {2048,2048,64,17},{2048,2176,192,16},{513,1025,2017,17},
    {17,19,32771,17},{64,64,32768,17},{64,128,192,17}
};

constexpr shape cases[]={
    {1,1,1,17},{1,137,67,17},{133,1,23,17},{17,33,65,17},{127,129,97,17},
    {513,1025,2017,17},{17,19,32771,17},{64,64,32768,17},{64,64,64,17},
    {128,64,128,17},{1024,1024,128,16},{1024,1024,128,17},
    {2048,2048,64,16},{2048,2048,64,17}
};

template<class A, class B>
void formats() {
    for (auto size : cases)
        for (bool rows : {false,true}) {
            check<A,B,bf16>(size,rows);
            check<A,B,half>(size,rows);
            check<A,B,float>(size,rows);
        }
    for (auto size : grouped_cases)
        for (auto kind : {mode::block,mode::column,mode::blocks,mode::vectors}) {
            check_grouped<A,B,bf16>(size,kind);
            check_grouped<A,B,half>(size,kind);
            check_grouped<A,B,float>(size,kind);
        }
    return;
}

int reject() {
    buffer<float> pool(vector<float>(4096,-123.f));
    buffer<bf8> x(4096),y(4096);
    auto a=x.matrix(64,64), bt=y.matrix(64,64);
    auto c=pool.matrix(64,64);
    buffer<float> s(64);
    auto ratio=s.matrix(1,1);
    int count=0;
    auto bad=[&](view<bf8> p, view<bf8> q, view<float> z, view<float> l, view<float> r) {
        try { launch(p,q,z,l,r); }
        catch (const std::invalid_argument&) { ++count; return; }
        throw std::runtime_error("accepted invalid input");
    };
    bad({},bt,c,ratio,ratio);
    bad(a,bt,{nullptr,1,1,64,64},ratio,ratio);
    bad(a,y.matrix(64,63),c,ratio,ratio);
    bad(x.matrix(0,64),bt,c,ratio,ratio);
    bad(a,bt,c,ratio,s.matrix(1,64));
    bad(a,bt,c,s.matrix(64,1),s.matrix(1,63));
    bad(a,bt,c,pool.matrix(1,1,4095),ratio);
    bad(a,{reinterpret_cast<bf8*>(pool.ptr+1),1,1,64,64},c,ratio,ratio);
    auto misaligned=reinterpret_cast<float*>(x.ptr+1);
    bad(a,bt,c,ratio,{misaligned,1,1,1,1});
    bad(a,bt,{misaligned,1,1,64,64},ratio,ratio);
    bad(x.matrix(INT_MAX,1),y.matrix(INT_MAX,1),pool.matrix(INT_MAX,INT_MAX),ratio,ratio);
    bad(x.matrix(64,65),y.matrix(64,65),c,ratio,ratio);
    finish();
    for (float value : pool.read()) if (value!=-123) throw std::runtime_error("invalid write");
    return count;
}

int reject_grouped() {
    using hk_fp8::group_k;
    buffer<float> pool(vector<float>(4096,-123.f)), s(64);
    buffer<bf8> x(64*192), y(64*192);
    auto bad=[&](view<float> l, view<float> r, group_k tag) {
        try { launch(x.matrix(64,192),y.matrix(64,192),pool.matrix(64,64),l,r,tag); }
        catch (const std::invalid_argument&) { return 1; }
        throw std::runtime_error("accepted invalid grouped scale");
    };
    const auto c=group_k::k128, f=group_k::k128_col_a;
    buffer<float> a(128);
    auto r=s.matrix(1,2);
    int count=0;
    count+=bad(a.matrix(64,2),r,static_cast<group_k>(0));
    count+=bad(a.matrix(64,2),r,f);
    count+=bad(a.matrix(2,64),r,c);
    count+=bad(a.matrix(2,64),a.matrix(64,2),f);
    count+=bad(a.matrix(64,2),s.matrix(2,1),c);
    count+=bad(a.matrix(64,2),s.matrix(2,2),c);
    count+=bad(pool.matrix(2,64,4095),r,f);
    count+=bad(a.matrix(64,2),pool.matrix(1,2),c);
    count+=bad({reinterpret_cast<float*>(x.ptr+1),1,1,2,64},r,f);
    count+=bad({reinterpret_cast<float*>(UINTPTR_MAX-3),1,1,2,64},r,f);
    count+=bad(s.matrix(2,64,63),r,f);
    finish();
    for (float value : pool.read()) if (value!=-123) throw std::runtime_error("invalid write");
    return count;
}
} // namespace

int main() {
    try {
        formats<kittens::fp8e4m3,kittens::fp8e4m3>();
        formats<kittens::fp8e4m3,kittens::bf8>();
        formats<kittens::bf8,kittens::fp8e4m3>();
        formats<kittens::bf8,kittens::bf8>();
        int rejected=reject();
        int groups=reject_grouped();
        std::cout<<"PASS grouped cases="<<48*std::size(grouped_cases)<<" rejected="<<groups
                 <<" split=48x10 graph=48x1x10\n";
        std::cout<<"PASS scaled GEMM cases="<<24*std::size(cases)<<" rejected="<<rejected
                 <<" split=24x10 graph=24x1x10\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
