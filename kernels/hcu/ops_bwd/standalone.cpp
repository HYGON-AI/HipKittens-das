// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "kernel.cuh"
#include "tests/common/test.hpp"

namespace {
using namespace test;
using namespace hk_ops;
namespace bw=hk_ops::backward;
int passed=0,rejected=0;

template<class T>
T narrow(float x) {
    if constexpr (std::is_same_v<T,bf16>) return quantize(x);
    else return std::bit_cast<T>(fp16_reference_bits(x));
}

template<class T>
void compare(const buffer<T>& device,int pad,const vector<double>& gold) {
    auto y=device.read();
    double err=0,ref=0;
    for (size_t i=0; i<y.size(); ++i) {
        double f=expand(y[i]);
        if (i<size_t(pad) || i-pad>=gold.size()) {
            if (f!=-123) throw std::runtime_error("overwrote guard");
        } else {
            double g=gold[i-pad];
            err+=(f-g)*(f-g);
            ref+=g*g;
        }
    }
    double tol=std::is_same_v<T,float> ? 3e-6 : std::is_same_v<T,half> ? .001 : .006;
    if (!(std::sqrt(err)<=tol*std::sqrt(ref)+1e-6*std::sqrt(gold.size())))
        throw std::runtime_error("incorrect gradient");
    ++passed;
    return;
}

template<class T>
void check(int rows,int d,int pad,hipStream_t st) {
    int size=rows*d;
    vector<T> x(size+pad),dy(size+pad),wt(d),cs(size),sn(size);
    std::mt19937 gen(43);
    std::uniform_real_distribution<float> dist(-1,1);
    for (auto v : {&x,&dy,&wt,&cs,&sn})
        for (auto& a : *v) a=narrow<T>(dist(gen));
    vector<T> init(size+pad+8,narrow<T>(-123));
    std::fill_n(init.begin()+pad,size,narrow<T>(NAN));
    buffer<T> a(x),b(dy),w(wt),c(cs),s(sn),y(init),dr(init);
    buffer<float> dw(vector<float>(d,NAN)),db(vector<float>(d,NAN));
    tensor<T> in(a.ptr+pad,{rows,d}),grad(b.ptr+pad,{rows,d}),dx(y.ptr+pad,{rows,d}),weight(w.ptr,{d});
    vector<double> gold(size);
    if (d<=256) for (int h : {d/2,d/2-3}) {
        for (int r=0; r<rows; ++r) for (int j=0; j<d; ++j) {
            int i=r*d+j;
            double v=expand(dy[pad+i]);
            if (j>=2*h) gold[i]=v;
            else {
                int t=r*h+j%h;
                int k=i+(j<h ? h : -h);
                gold[i]=v*expand(cs[t])+(j<h ? 1 : -1)*expand(dy[pad+k])*expand(sn[t]);
            }
        }
        bw::rotary<T>({grad.data(),{1,1,rows,d}},{c.ptr,{rows,h}},{s.ptr,{rows,h}},
                      {dx.data(),{1,1,rows,d}},st);
        HK_CHECK(hipStreamSynchronize(st));
        compare(y,pad,gold);
    }
    vector<T> prob(size,narrow<T>(1.f/d));
    buffer<T> p(prob);
    for (int r=0; r<rows; ++r) {
        double dot=0;
        for (int j=r*d; j<(r+1)*d; ++j) dot+=double(expand(prob[j]))*expand(dy[pad+j]);
        for (int j=r*d; j<(r+1)*d; ++j) gold[j]=expand(prob[j])*(expand(dy[pad+j])-dot);
    }
    bw::softmax(grad,{p.ptr,{rows,d}},dx,st);
    HK_CHECK(hipStreamSynchronize(st));
    compare(y,pad,gold);
    for (bool layer : {false,true}) {
        vector<double> gw(d),gb(d);
        vector<float> mean(rows),inv(rows);
        for (int r=0; r<rows; ++r) {
            double mu=0,sq=0,dot=0,gg=0;
            if (layer) for (int j=0; j<d; ++j) mu+=expand(x[pad+r*d+j]);
            mu/=d;
            for (int j=0; j<d; ++j) {
                double z=expand(x[pad+r*d+j])-mu;
                double v=double(expand(dy[pad+r*d+j]))*expand(wt[j]);
                sq+=z*z;
                dot+=z*v;
                if (layer) gg+=v;
            }
            double f=1/std::sqrt(sq/d+1e-5);
            mean[r]=float(mu);
            inv[r]=float(f);
            for (int j=0; j<d; ++j) {
                int i=r*d+j;
                double z=expand(x[pad+i])-mu,v=expand(dy[pad+i]);
                gold[i]=f*(v*expand(wt[j])-gg/d-z*f*f*dot/d);
                gw[j]+=v*z*f;
                gb[j]+=v;
            }
        }
        buffer<float> m(mean),u(inv);
        bw::norm_options<T> o;
        o.d_residual={dr.ptr+pad,{rows,d}};
        o.dw_fp32={dw.ptr,{d}};
        if (layer) o.db_fp32={db.ptr,{d}};
        for (bool saved : {false,true}) {
            if (saved) {
                o.rstd={u.ptr,{rows}};
                if (layer) o.mean={m.ptr,{rows}};
            }
            if (layer) bw::layernorm(grad,in,weight,dx,o,st);
            else bw::rmsnorm(grad,in,weight,dx,o,st);
            HK_CHECK(hipStreamSynchronize(st));
            compare(y,pad,gold);
            compare(dr,pad,gold);
            compare(dw,0,gw);
            if (layer) compare(db,0,gb);
        }
    }
    auto reject=[&](auto fn) {
        try { fn(); }
        catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("accepted invalid backward argument");
    };
    bw::norm_options<T> bad;
    reject([&]{ bw::softmax(grad,in,grad,st); });
    reject([&]{ bw::softmax(grad,weight,dx,st); });
    bad.dw_fp32=bad.db_fp32={dw.ptr,{d}};
    reject([&]{ bw::layernorm(grad,in,weight,dx,bad,st); });
    bad={};
    bad.rstd={dw.ptr,{rows}};
    reject([&]{ bw::layernorm(grad,in,weight,dx,bad,st); });
    bad={};
    bad.d_residual=dx;
    reject([&]{ bw::rmsnorm(grad,in,weight,dx,bad,st); });
    bad={};
    bad.eps=0.f;
    reject([&]{ bw::layernorm(grad,in,weight,dx,bad,st); });
    return;
}

template<class T>
void check_attention(hipStream_t st) {
    using KV=attention::kv_view<T>;
    for (int d : {32,64,128,256}) {
        // Two equal keys and two grouped queries. With constant V,
        // logits have zero gradient and each value receives two ones.
        int n=4*d;
        vector<T> ones(n,narrow<T>(1.f));
        vector<T> init(n,narrow<T>(NAN));
        buffer<T> a(ones),b(ones),c(ones),delta(init),keys(init),values(init);
        buffer<float> lse(vector<float>(4,std::log(2.f)+1.f));
        tensor<T> q(a.ptr,{1,2,2,d}), k(b.ptr,{1,2,1,d}), v(c.ptr,{1,2,1,d});
        tensor<T> dq(delta.ptr,{1,2,2,d}), dk(keys.ptr,{1,2,1,d}), dv(values.ptr,{1,2,1,d});
        tensor<float> l(lse.ptr,{1,2,2});
        bw::attention(q,q,k,v,q,l,dq,dk,dv,false,0,{},1.f/d,st);
        HK_CHECK(hipStreamSynchronize(st));
        auto check_all=[&](auto& x,int count,float expected) {
            auto data=x.read();
            for (int j=0; j<count; ++j)
                if (expand(data[j])!=expected) throw std::runtime_error("bad attention gradient");
            ++passed;
            return;
        };
        check_all(delta,n,0);
        check_all(keys,2*d,0);
        check_all(values,2*d,2);
        buffer<int32_t> cq(vector<int32_t>{0,0,2}), ck(vector<int32_t>{0,0,0});
        tensor<T> x(a.ptr,{2,2,d}), dx(delta.ptr,{2,2,d});
        KV empty(nullptr,0,1,d);
        HK_CHECK(hipMemsetAsync(delta.ptr,255,n*sizeof(T),st));
        vector<float> neg_inf(4,-INFINITY);
        HK_CHECK(hipMemcpyAsync(lse.ptr,neg_inf.data(),4*sizeof(float),hipMemcpyHostToDevice,st));
        bw::attention_varlen(x,x,empty,empty,x,{lse.ptr,{2,2}},dx,empty,empty,
                             {cq.ptr,3},{ck.ptr,3},2,0,false,{},std::nullopt,st);
        HK_CHECK(hipStreamSynchronize(st));
        check_all(delta,n,0);
        try {
            bw::attention(q,q,k,v,q,l,dq,dk,dk,false,0,{},std::nullopt,st);
            throw std::runtime_error("accepted overlapping gradients");
        } catch (const std::invalid_argument&) { ++rejected; }
    }
    return;
}
} // namespace
int main() {
    hipStream_t stream{};
    HK_CHECK(hipStreamCreate(&stream));
    for (int d : {16,128,304,1792,4096}) for (int pad : {0,9}) {
        check<kittens::bf16>(129,d,pad,stream);
        check<kittens::half>(129,d,pad,stream);
    }
    check_attention<kittens::bf16>(stream);
    check_attention<kittens::half>(stream);
    HK_CHECK(hipStreamDestroy(stream));
    std::cout<<"PASS backward outputs="<<passed<<" rejects="<<rejected<<'\n';
    return 0;
}
