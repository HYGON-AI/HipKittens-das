// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <algorithm>
#include <atomic>
#include <bit>
#include <stdexcept>
#include <array>
#include <climits>
#include <cmath>
#include <span>
#include <string_view>

namespace hk_mla {
namespace detail {
inline void require(bool ok,const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
    return;
}
using namespace kittens;
template<class T> concept narrow = std::is_same_v<T,bf16> || std::is_same_v<T,half>;

struct storage {
    void* ptr=nullptr;
    int rank=0, d[4]{}, pitch=0;
    size_t bytes=0;
    bool matches(std::initializer_list<int> dims) const {
        return int(dims.size())==rank && std::equal(dims.begin(),dims.end(),d);
    }
    bool disjoint(const storage& x) const {
        return !bytes || !x.bytes || uintptr_t(ptr)+bytes<=uintptr_t(x.ptr) ||
               uintptr_t(x.ptr)+x.bytes<=uintptr_t(ptr);
    }
    void check(int dev) const {
        if (!bytes) return;
        hipPointerAttribute_t a{};
        require(hipPointerGetAttributes(&a,ptr)==hipSuccess &&
                a.type==hipMemoryTypeDevice && a.device==dev,"wrong device allocation");
        hipDeviceptr_t base{};
        size_t n=0;
        HK_CHECK(hipMemGetAddressRange(&base,&n,ptr));
        require(uintptr_t(ptr)>=uintptr_t(base) && uintptr_t(ptr)-uintptr_t(base)<=n &&
                bytes<=n-(uintptr_t(ptr)-uintptr_t(base)),"allocation too small");
        return;
    }
};
} // namespace detail

// Contiguous by default. Only a rank-two page table may have a row pitch.
template<class T> class view {
    detail::storage x;
public:
    view()=default;
    view(T* data,std::span<const int64_t> shape,int64_t pitch=0) {
        using detail::require;
        require(!shape.empty() && shape.size()<=4,"expected rank 1 to 4");
        x.rank=int(shape.size());
        size_t n=sizeof(T);
        for (int i=x.rank-1;i>=0;--i) {
            int64_t u=shape[i];
            require(u>=0 && u<=INT_MAX && (!u || n<=size_t(INT64_MAX/u)),"invalid extent");
            x.d[i]=int(u);
            n*=u;
        }
        if (pitch) {
            require(std::is_same_v<T,int> && x.rank==2 && pitch>=x.d[1] &&
                    pitch<=INT_MAX,"invalid page table pitch");
            x.pitch=int(pitch);
            if (n) {
                size_t count=size_t(x.d[0]-1)*pitch+x.d[1];
                require(count<=INT64_MAX/sizeof(T),"page table size overflow");
                n=count*sizeof(T);
            }
        }
        require(!n || (data && uintptr_t(data)%alignof(T)==0 && uintptr_t(data)<=UINTPTR_MAX-n),
                "invalid tensor address");
        x.ptr=data;
        x.bytes=n;
    }
    view(T* data,std::initializer_list<int64_t> shape,int64_t pitch=0)
        : view(data,std::span<const int64_t>(shape),pitch) {}
    const detail::storage& get() const { return x; }
};

struct options {
    bool causal=false;
    int64_t causal_offset=0;
    int window_left=-1,window_right=-1;
    float scale=1.f/24.f;
    view<float> lse{};
    hipStream_t stream=nullptr;
};

struct scales {
    view<float> kv, q{}, v{}, out{};
};

namespace detail {
enum class topology { dense, packed, paged, paged_packed };
struct index {
    topology kind=topology::dense;
    view<int> cq{},ck{},table{},length{};
    int max_q=0,max_k=0;
};

inline int units(int device) {
    static std::atomic<int> cache[16]{};
    if (unsigned(device)<16) {
        int n=cache[device].load(std::memory_order_relaxed);
        if (n) return n;
    }
    hipDeviceProp_t prop{};
    HK_CHECK(hipGetDeviceProperties(&prop,device));
    std::string_view name=prop.gcnArchName;
    require(name.substr(0,name.find(':'))==arch::target && prop.warpSize==64 &&
            prop.multiProcessorCount>0,"expected matching Wave64 device");
    if (unsigned(device)<16) cache[device].store(prop.multiProcessorCount,std::memory_order_relaxed);
    return prop.multiProcessorCount;
}

struct args {
    const void *q,*kv;
    void* o;
    const int *cq,*ck,*table,*length;
    const float *sq,*sk,*sv,*so;
    float *lse,*part;
    int b,h,nq,nk,tq,active_tq,tk,page,shift,pages,pitch,iq,io,fq,fk,fo,splits;
    int64_t lo,hi;
    float scale;
};

// Format numbers are private to the launch boundary. Half types are 0/1,
// OCP E4M3FN and E5M2 are 2/3. Typed entry points restrict valid triples.
inline args prepare(storage q,storage k,storage o,int fq,int fk,int fo,
                    index idx,options opt,scales sc,int& cu) {
    bool packed=idx.kind==topology::packed || idx.kind==topology::paged_packed;
    bool paged=idx.kind==topology::paged || idx.kind==topology::paged_packed;
    auto cq=idx.cq.get(),ck=idx.ck.get(),tab=idx.table.get(),len=idx.length.get();
    auto sq=sc.q.get(),sk=sc.kv.get(),sv=sc.v.get(),so=sc.out.get(),l=opt.lse.get();
    require(q.rank==(packed?3:4) && q.d[q.rank-1]==576 && q.bytes && o.rank==q.rank &&
            o.d[o.rank-1]==512 && std::equal(q.d,q.d+q.rank-1,o.d),"expected Q[...,H,576] and O[...,H,512]");
    args p{};
    p.q=q.ptr; p.kv=k.ptr; p.o=o.ptr;
    p.fq=fq; p.fk=fk; p.fo=fo;
    p.h=q.d[q.rank-2];
    p.b=packed ? cq.d[0]-1 : q.d[0];
    p.nq=packed ? idx.max_q : q.d[1];
    require(p.b>0 && p.nq>0 && (!packed || cq.matches({p.b+1})),"invalid query prefix or bound");
    int64_t total=packed ? q.d[0] : int64_t(p.b)*p.nq;
    const int64_t active=packed ? std::min(total,int64_t(p.b)*p.nq) : total;
    require(total<=INT_MAX && active<=INT_MAX/p.h,"query grid too large");
    p.active_tq=int(active);
    p.tq=int(total);
    p.cq=static_cast<int*>(cq.ptr);
    p.ck=static_cast<int*>(ck.ptr);
    p.table=static_cast<int*>(tab.ptr);
    p.length=static_cast<int*>(len.ptr);
    if (paged) {
        p.page=k.d[1]; p.pages=k.d[0]; p.nk=idx.max_k;
        require(p.page>0 && p.nk>=0 && (k.matches({p.pages,p.page,576}) ||
                k.matches({p.pages,p.page,1,576})),"expected cache [pages,P,(1),576]");
        require(tab.rank==2 && tab.d[0]==p.b && int64_t(tab.d[1])*p.page>=p.nk &&
                len.matches({p.b}) && (!p.nk || p.pages),"invalid page table, pool or lengths");
        p.shift=std::has_single_bit(unsigned(p.page)) ? std::countr_zero(unsigned(p.page)) : -1;
        p.pitch=tab.pitch ? tab.pitch : tab.d[1];
    } else if (packed) {
        p.tk=k.d[0]; p.nk=idx.max_k;
        require((k.matches({p.tk,576}) || k.matches({p.tk,1,576})) &&
                ck.matches({p.b+1}) && p.nk>=0,
                "invalid packed KV or prefix");
    } else {
        p.nk=k.d[1];
        require(k.matches({p.b,p.nk,576}) || k.matches({p.b,p.nk,1,576}),
                "expected KV [B,Nk,(1),576]");
    }
    if (l.rank) require(packed ? l.matches({p.h,p.tq}) :
        (l.matches({p.b,p.h,p.nq}) || l.matches({p.b,p.h,1,p.nq})),"invalid LSE shape");
    p.lse=static_cast<float*>(l.ptr);
    require(std::isfinite(opt.scale),"scale must be finite");
    require(!(packed || paged) || !opt.causal_offset,"offset is dense-only");
    // Preserve the clipping result for extreme signed offsets and window radii.
    int64_t center=std::clamp<int64_t>(opt.causal_offset,-3LL*INT_MAX,3LL*INT_MAX);
    p.lo=opt.window_left<0 ? -4LL*INT_MAX : center-opt.window_left;
    p.hi=opt.causal ? center : opt.window_right<0 ? 4LL*INT_MAX : center+opt.window_right;
    p.scale=opt.scale;
    if (fk>=2) {
        auto per_head=[&](storage x) { return x.matches({1}) || x.matches({p.h}); };
        require(sk.matches({1}) && (!sv.rank || sv.matches({1})),"expected kv_scale and optional v_scale [1]");
        require(fq<2 ? !sq.rank : per_head(sq),"invalid or missing q_scale");
        require(fo!=2 ? !so.rank : per_head(so),"invalid or missing out_scale");
        p.sq=static_cast<float*>(sq.ptr); p.sk=static_cast<float*>(sk.ptr);
        p.sv=sv.rank ? static_cast<float*>(sv.ptr) : p.sk;
        p.so=static_cast<float*>(so.ptr);
        p.iq=sq.d[0]>1; p.io=so.d[0]>1;
    }
    int dev=0;
    HK_CHECK(hipGetDevice(&dev));
    if (opt.stream) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(opt.stream,&owner));
        require(owner==dev,"stream device mismatch");
    }
    cu=units(dev);
    o.check(dev); l.check(dev);
    require(o.disjoint(l),"outputs overlap");
    for (auto x:{q,k,cq,ck,tab,len,sq,sk,sv,so}) {
        x.check(dev);
        require(o.disjoint(x) && l.disjoint(x),"output overlaps input");
    }
    p.splits=1;
    return p;
}

// A compact packed grid uses floor(cu_q[b]*H/M)+b as its monotone key.
// Any spare block returns before the first barrier.
struct sequence {
    int base,count,nk;
    int64_t ks,lo,hi;
    const int* table;
    template<int M> __device__ bool init(const args& p) {
        int pos=blockIdx.x,b=0,qs=0,nq=p.nq,tile=0;
        auto scalar=[](const int* x) { return int(__builtin_amdgcn_readfirstlane(*x)); };
        if (p.cq) {
            int limit=scalar(p.cq+p.b);
            if (unsigned(limit)>unsigned(p.active_tq) || !limit) return false;
            int high=p.b;
            while (high-b>1) {
                int mid=b+(high-b)/2;
                int x=scalar(p.cq+mid);
                if (unsigned(x)>unsigned(limit)) return false;
                if (int64_t(x)*p.h/M+mid<=pos) b=mid;
                else high=mid;
            }
            qs=scalar(p.cq+b);
            int qe=scalar(p.cq+b+1);
            if (qs<0 || qe<=qs || qe>limit || qe-qs>p.nq || (!b && qs)) return false;
            nq=qe-qs; tile=pos-qs*p.h/M-b;
        } else {
            int per=1+(nq*p.h-1)/M;
            b=pos/per; tile=pos%per; qs=b*nq;
        }
        if (tile<0 || tile>(nq*p.h-1)/M) return false;
        base=qs*p.h+tile*M;
        count=min(M,nq*p.h-tile*M);
        table=nullptr; ks=0;
        if (p.page) {
            nk=scalar(p.length+b);
            if (unsigned(nk)>unsigned(p.nk)) nk=0;
            if (nk) table=p.table+size_t(b)*p.pitch;
        } else if (p.ck) {
            int s=scalar(p.ck+b),e=scalar(p.ck+b+1);
            ks=s;
            nk=s>=0 && e>=s && e<=p.tk && e-s<=p.nk && (b || !s) ? e-s : 0;
        } else {
            nk=p.nk;
            ks=int64_t(b)*nk;
        }
        int64_t shift=(p.page || p.cq ? nk-nq : 0)-int64_t(qs);
        lo=p.lo+shift; hi=p.hi+shift+1;
        return true;
    }
    __device__ int clip(int64_t x) const { return x<=0 ? 0 : x>=nk ? nk : int(x); }
    template<int K> __device__ void range(const args& p,int& begin,int& end) const {
        int l=clip(lo+base/p.h),r=clip(hi+(base+count-1)/p.h);
        int blocks=r>l ? 1+(r-l-1)/K : 0;
        int64_t part=blockIdx.y;
        begin=clip(l+(blocks*part/p.splits)*K);
        end=min(r,clip(l+(blocks*(part+1)/p.splits)*K));
        return;
    }
    __device__ int64_t address(const args& p,int t) const {
        if (!p.page) return ks+t;
        int ix=t/p.page,id=table[ix];
        return unsigned(id)<unsigned(p.pages) ? int64_t(id)*p.page+(t%p.page) : -1;
    }
};
} // namespace detail
} // namespace hk_mla
