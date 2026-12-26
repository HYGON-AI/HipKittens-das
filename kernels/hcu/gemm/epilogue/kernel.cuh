// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "tile.cuh"

namespace hk_gemm::epilogue {
struct number {
    float value;
    number(float x) : value(x) {}
    number(bool) = delete;
};

template<scalar T> struct options {
    tensor<T> bias,residual,gamma,cos,sin,cos_sin,wk,wv,out_k,out_v,hg;
    tensor<float> r,scale,partials;
    std::optional<number> alpha,eps;
};

namespace impl {
using hk_ops::detail::require;
inline gd::Slot pool[16][4];

// Views are non-owning. Validate each complete allocation span before submitting any work.
template<scalar T>
inline void check(op mode,tensor<T> a,tensor<T> w,tensor<T> y,const options<T>& o,hipStream_t st) {
    require(mode>=op::noop && mode<=op::residual_rms_gamma,"unknown epilogue");
    int m=a.rows(),k=a.cols(),n=w.rows(),v=o.wk.rows();
    require(a.rank()==2 && w.rank()==2 && w.cols()==k,"expected A[M,K], W[N,K]");
    hk_gemm::validate(m,n,k);
    bool gate=mode==op::swiglu || mode==op::rmsnorm_swiglu;
    bool qkv=mode==op::qkv,rot=qkv || mode==op::rope || mode==op::rmsnorm_rope;
    bool prod=mode>=op::inv_rms;
    bool norm=mode==op::rmsnorm || mode==op::rmsnorm_scale || mode==op::rmsnorm_swiglu ||
              mode==op::rmsnorm_rope || qkv;
    auto vec=[](const auto& t,int size) { return t.rank()==1 && t.cols()==size; };
    auto mat2=[](const auto& t,int rows,int cols) {
        return t.rank()==2 && t.rows()==rows && t.cols()==cols;
    };
    require((!gate || n%2==0) && mat2(y,m,gate?n/2:n),"invalid output width");
    require(bool(o.bias)==(mode==op::bias) && (!o.bias || vec(o.bias,n)),"invalid bias");
    require(bool(o.residual)==(mode==op::residual_add || mode>=op::residual_rms) &&
            (!o.residual || o.residual.matches(y)),"invalid residual");
    require(bool(o.gamma)==(mode==op::rmsnorm_scale || mode==op::residual_rms_gamma) &&
            (!o.gamma || vec(o.gamma,n)),"invalid gamma");
    require(bool(o.hg)==(mode==op::residual_rms_gamma) && (!o.hg || o.hg.matches(y)),"invalid hg");
    require(bool(o.r)==(prod || norm) && (!o.r || vec(o.r,m)),"invalid row factors");
    require(!o.partials || (prod && mat2(o.partials,1+(n-1)/16,m)),"invalid RMS partials");
    require(!o.eps || (prod && std::isfinite(o.eps->value) && o.eps->value>0),"invalid epsilon");
    require(int(bool(o.scale))+int(bool(o.alpha))==int(mode==op::scale) &&
            (!o.scale || vec(o.scale,1)) && (!o.alpha || std::isfinite(o.alpha->value)),"invalid scale");
    if (qkv) {
        require(mat2(o.wk,v,k) && o.wv.matches(o.wk) && mat2(o.out_k,m,v) && o.out_v.matches(o.out_k),
                "invalid K/V projection shapes");
        require(tile_count(m,64)*(tile_count(n,64)+2LL*tile_count(v,64))<=INT_MAX,"grid overflow");
    } else require(!o.wk && !o.wv && !o.out_k && !o.out_v,"unexpected K/V views");
    if (rot) {
        int64_t d=o.cos_sin?o.cos_sin.cols():2LL*o.cos.cols();
        require(d>0 && d%2==0 && n%d==0 && (!qkv || v%d==0),"invalid rotary head width");
        require(o.cos_sin ? !o.cos && !o.sin && mat2(o.cos_sin,m,d) :
                mat2(o.cos,m,d/2) && o.sin.matches(o.cos),"invalid rotary tables");
    } else require(!o.cos_sin && !o.cos && !o.sin,"unexpected rotary tables");
    int device;
    HK_CHECK(hipGetDevice(&device));
    hk_ops::detail::checked_cu(device);
    if (st) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(st,&owner));
        require(owner==device,"wrong stream device");
    }
    struct span { uintptr_t begin,end; };
    std::array<span,18> seen{};
    int count=0;
    auto add=[&](const auto& t,bool output=false) {
        if (!t) return;
        hipPointerAttribute_t attr{};
        HK_CHECK(hipPointerGetAttributes(&attr,t.data()));
        require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected local device memory");
        hipDeviceptr_t base{};
        size_t bytes;
        HK_CHECK(hipMemGetAddressRange(&base,&bytes,t.data()));
        require(t.bytes()<=bytes && t.address()-uintptr_t(base)<=bytes-t.bytes(),"view exceeds allocation");
        span s{t.address(),t.address()+t.bytes()};
        if (output) for (int i=0;i<count;i++)
            require(s.end<=seen[i].begin || s.begin>=seen[i].end,"overlapping output");
        seen[count++]=s;
    };
    for (auto t : {a,w,o.bias,o.residual,o.gamma,o.cos,o.sin,o.cos_sin,o.wk,o.wv}) add(t);
    add(o.scale);
    add(o.r,prod);
    for (auto t : {y,o.out_k,o.out_v,o.hg}) add(t,true);
    add(o.partials,true);
    return;
}

template<op O,scalar T>
inline void run(tensor<T> a,tensor<T> w,tensor<T> y,const options<T>& o,hipStream_t st) {
    params<O,T> p{};
    int m=p.m=a.rows(),n=p.n=w.rows(),k=p.k=a.cols();
    p.x=a.data();
    p.w=w.data();
    p.y=y.data();
    if constexpr (O==op::bias) p.bias=o.bias.data();
    if constexpr (O==op::scale) {
        p.alpha=o.scale.data();
        p.value=o.alpha?o.alpha->value:0.f;
    }
    if constexpr (O==op::residual_add || O>=op::residual_rms) p.residual=o.residual.data();
    if constexpr (normalized<O>) p.r=o.r.data();
    if constexpr (O==op::rmsnorm_scale || O==op::residual_rms_gamma) p.gamma=o.gamma.data();
    if constexpr (O==op::residual_rms_gamma) p.hg=o.hg.data();
    if constexpr (rotated<O>) {
        p.cs=o.cos_sin?o.cos_sin.data():o.cos.data();
        p.sn=o.sin.data();
        p.half_d=o.cos_sin?o.cos_sin.cols()/2:o.cos.cols();
    }
    int v=0;
    if constexpr (O==op::qkv) {
        p.wk=o.wk.data();
        p.wv=o.wv.data();
        p.yk=o.out_k.data();
        p.yv=o.out_v.data();
        v=p.v=o.wk.rows();
    }
    bool aligned=!((a.address()|w.address()|y.address()|o.wk.address()|o.wv.address()|
                    o.out_k.address()|o.out_v.address())&15);
    bool full=aligned && m%64==0 && n%64==0 && v%64==0 && k%32==0;
    int blocks=tile_count(m,64)*(tile_count(n,64)+(v?2*tile_count(v,64):0));
    int gm=m/128,gn=n/128+2*(v/128),grid=gm*gn;
    bool large=full && m%128==0 && n%128==0 && v%128==0;
    bool tall=large && !paired<O> && m%256==0 && k>=1024 &&
              grid/2>=128*tile_count(grid/2,144) && int64_t(m)*k<=INT_MAX && int64_t(n)*k<=INT_MAX;
#ifdef KITTENS_GFX938
    large=large && (paired<O> || grid>=128);
    int group=gm>=32 && gn>=56 && k>=2048?4:1;
#else
    large=large && (paired<O> || (k>=1024 && grid>80) ||
                   (k>=512 && grid>=120 && (grid<=160 || grid>=192)));
    int group=gm>=24 && gn>=56 && k>=2048?(k<4096?8:4):1;
#endif
    int s=1;
    if (!large && !tall && blocks<=128 && k>=2048) {
        int limit=std::min({16,k/256,std::max(2,192/blocks)});
        while (2*s<=limit) s*=2;
    }
    hipStreamCaptureStatus cap=hipStreamCaptureStatusNone;
    if (s>1 || producer<O>) HK_CHECK(hipStreamIsCapturing(st,&cap));
    if (cap!=hipStreamCaptureStatusNone) {
        s=1;
        require(!producer<O> || o.partials,"graph capture requires explicit RMS partials");
    }
    size_t words=producer<O> && !o.partials ? size_t(m)*(1+(n-1)/16) : 0;
    size_t groups=(words+4095)/4096;
    while (s>1 && groups+size_t(blocks)*s>gd::max_partials) s/=2;
    int need=s>1?blocks*s:0;
    auto issue=[&](arch::f32x4* tmp,float* part) {
        if constexpr (producer<O>) p.part=part;
        auto launch_tile=[&]<int M,int N,int K,bool Mask=false,bool Split=false>(int count,int grouping) {
            fused<M,N,K,Mask,Split><<<count,M==64?256:512,0,st>>>(p,grouping,tmp,s);
        };
        if (s>1) {
            if constexpr (!paired<O>) {
                if (full && k%64==0)
                    gemm_small_bk64<true><<<need,256,0,st>>>(
                        mat<T>{p.x,1,1,m,k},mat<T>{p.w,1,1,n,k},mat<T>{p.y,1,1,m,n},tmp,s);
                else launch_tile.template operator()<64,64,32,true,true>(need,1);
            } else launch_tile.template operator()<64,64,32,true,true>(need,1);
            HK_CHECK(hipGetLastError());
            merge<<<blocks,256,0,st>>>(p,tmp,s);
        } else if (tall) {
            if constexpr (!paired<O>) launch_tile.template operator()<256,128,32>(grid/2,4);
        } else if (large) {
            if (k%64==0) launch_tile.template operator()<128,128,64>(grid,group);
            else launch_tile.template operator()<128,128,32>(grid,group);
        } else if (full) {
            if (k%64==0) launch_tile.template operator()<64,64,64>(blocks,1);
            else launch_tile.template operator()<64,64,32>(blocks,1);
        } else launch_tile.template operator()<64,64,32,true>(blocks,1);
        HK_CHECK(hipGetLastError());
        if constexpr (producer<O>) {
            rms_reduce<><<<1+(m-1)/16,256,0,st>>>(o.r.data(),part,m,n,o.eps?o.eps->value:1.e-5f);
            HK_CHECK(hipGetLastError());
        }
    };
    if (groups>gd::max_partials) {
        void* mem=nullptr;
        HK_CHECK(hipMallocAsync(&mem,words*sizeof(float),st));
        try { issue(nullptr,static_cast<float*>(mem)); }
        catch (...) { (void)hipFreeAsync(mem,st); throw; }
        HK_CHECK(hipFreeAsync(mem,st));
    } else if (groups || need) {
        gd::PoolLease<pool> lease(st,int(groups)+need);
        issue(lease.data(),o.partials?o.partials.data():reinterpret_cast<float*>(lease.data())+4096*need);
        lease.release();
    } else issue(nullptr,o.partials.data());
    return;
}
} // namespace impl

template<scalar T>
inline void launch(op mode,tensor<T> a,tensor<T> w,tensor<T> y,const options<T>& o={},
                   hipStream_t stream=nullptr) {
    impl::check(mode,a,w,y,o,stream);
    switch (mode) {
    case op::noop:
        hk_gemm::launch(mat<T>{a.data(),1,1,a.rows(),a.cols()},mat<T>{w.data(),1,1,w.rows(),w.cols()},
                        mat<T>{y.data(),1,1,y.rows(),y.cols()},stream);
        return;
    case op::silu: impl::run<op::silu>(a,w,y,o,stream); return;
    case op::scale: impl::run<op::scale>(a,w,y,o,stream); return;
    case op::bias: impl::run<op::bias>(a,w,y,o,stream); return;
    case op::residual_add: impl::run<op::residual_add>(a,w,y,o,stream); return;
    case op::rmsnorm: impl::run<op::rmsnorm>(a,w,y,o,stream); return;
    case op::rmsnorm_scale: impl::run<op::rmsnorm_scale>(a,w,y,o,stream); return;
    case op::swiglu: impl::run<op::swiglu>(a,w,y,o,stream); return;
    case op::rmsnorm_swiglu: impl::run<op::rmsnorm_swiglu>(a,w,y,o,stream); return;
    case op::rope: impl::run<op::rope>(a,w,y,o,stream); return;
    case op::rmsnorm_rope: impl::run<op::rmsnorm_rope>(a,w,y,o,stream); return;
    case op::qkv: impl::run<op::qkv>(a,w,y,o,stream); return;
    case op::inv_rms: impl::run<op::inv_rms>(a,w,y,o,stream); return;
    case op::residual_rms: impl::run<op::residual_rms>(a,w,y,o,stream); return;
    case op::residual_rms_gamma: impl::run<op::residual_rms_gamma>(a,w,y,o,stream); return;
    }
    return;
}
} // namespace hk_gemm::epilogue
