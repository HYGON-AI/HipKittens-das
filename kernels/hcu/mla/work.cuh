// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "decode.cuh"

namespace hk_mla {
// Page bounds index the global array of page IDs. kv_offset counts tokens.
struct work_info {
    int32_t batch_idx,partial_qo_loc,qo_start,qo_end,kv_start,kv_end,kv_offset,padding;
};
static_assert(sizeof(work_info)==32 && std::is_trivial_v<work_info> &&
              std::is_standard_layout_v<work_info>);

namespace detail {
struct partials {
    float* values;
    float* logs;
    int tokens;
};

inline partials buffers(storage out,storage lse,int h) {
    if (!out.rank && !lse.rank) return {};
    // The scheduler counts tokens, even when a slot packs several queries.
    int n=out.d[0],width=out.d[1];
    bool flat=out.rank==3 && out.d[2]==512 && width%h==0;
    int m=flat ? width/h : width;
    require((flat || out.matches({n,m,h,512})) && m>0 && n<=INT_MAX/m,
            "expected partial output [S,M*H,512] or [S,M,H,512]");
    int64_t heads=int64_t(m)*h;
    bool folded=heads<=INT_MAX && (lse.matches({n,int(heads)}) || lse.matches({n,int(heads),1}));
    require(folded || lse.matches({n,m,h}) || lse.matches({n,m,h,1}),
            "expected partial LSE [S,M*H] or [S,M,H] with an optional trailing 1");
    return {static_cast<float*>(out.ptr),static_cast<float*>(lse.ptr),n*m};
}

inline int records(storage s,int width) {
    require(!s.pitch && ((s.rank==1 && s.d[0]%width==0) ||
            (s.rank==2 && s.d[1]==width)),"invalid metadata record shape");
    return s.rank==1 ? s.d[0]/width : s.d[0];
}

template<class T,int I,bool Compressed,bool Aligned>
__global__ __launch_bounds__(256,1) void persistent(args p,const int* indptr,
                                                  const int* info,int works,partials dst) {
    // These bases survive the entire persistent loop. Keep them in vector
    // registers so scalar page lookups and prefetches fit alongside the loop.
    auto pin=[&]() {
        asm volatile("" : "+v"(p.page), "+v"(p.scale), "+v"(p.b), "+v"(p.hi));
        asm volatile("" : "+v"(p.q), "+v"(p.kv), "+v"(p.o), "+v"(p.lse),
                          "+v"(p.length), "+v"(p.table), "+v"(dst.values), "+v"(dst.logs),
                          "+v"(info), "+v"(p.tq), "+v"(p.h), "+v"(p.tk), "+v"(p.pages));
        if constexpr (!Compressed) {
            p.fo=std::is_same_v<T,half>;
        }
    };
    pin();
    constexpr int M=16*I;
    int head=(blockIdx.y+blockIdx.z*gridDim.y)*M;
    if (unsigned(head)>=unsigned(p.h)) return;
    p.packed=true;
    int token_order=p.token_major;
    auto read=sequence::scalar;
    int first=read(indptr+blockIdx.x),end=read(indptr+blockIdx.x+1);
    if (first<0 || end>works) return;
    // Keep one loop live across the MMAC pipeline. Revisit a work record
    // for its next query, then advance to the next record with step zero.
    int step=0;
    for (int i=first;i<end;) {
        asm volatile("" : "+v"(dst.tokens), "+v"(i), "+v"(end));
        const int* item=info+size_t(i++)*8;
        int b=read(item),part=read(item+1),qs=read(item+2),qe=read(item+3);
        int s=read(item+4),e=read(item+5),offset=read(item+6);
        if (unsigned(b)>=unsigned(p.b) || qs<0 || qs>=qe || qe>p.tq ||
            (part>=0 && part>dst.tokens-(qe-qs))) continue;
        // Invalid page metadata leaves the visible range empty.
        sequence seq{};
        if (s>=0 && e>s && e<=p.tk && offset>=0) {
            int tail=p.page==1 || offset ? p.page : read(p.length+b);
            int64_t tokens=int64_t(e-s-1)*p.page+tail;
            if (tail>0 && tail<=p.page && tokens<=INT_MAX) {
                seq.table=p.table+s;
                seq.nk=int(tokens);
            }
        }
        // Each CTA owns disjoint heads for every query in this worker.
        // Clipping the token count here removes the per-step window mask.
        int q=qs+step;
        if (q+1==qe) step=0;
        else { ++step; --i; }
        int skip=p.hi==0 ? max(0,qe-1-q-max(offset,0)) : 0;
        int stop=max(0,seq.nk-skip);
        asm volatile("" : "+v"(token_order));
        p.token_major=token_order;
        pin();
        seq.base=q*p.h+head;
        seq.count=min(M,p.h-head);
        size_t row=(size_t(part)+(q-qs))*p.h+head;
        decode::tile<T,I,true,Compressed,true,Aligned>(p,seq,0,stop,
            part<0 ? nullptr : dst.values+row*512,part<0 ? nullptr : dst.logs+row);
        __syncthreads();
    }
    return;
}

inline void execute_work(storage q,storage kv,storage out,int fq,int fk,int fo,
        view<int> pages,view<int> lens,view<int> indptr,view<int> info,
        view<float> split,view<float> logs,options opt,scales sc={}) {
    require(!opt.workspace.get().rank && !opt.num_kv_splits && opt.window_left<0 &&
            opt.window_right<0,"the work list owns partitioning and masking");
    int cu;
    args p=prepare(q,kv,out,fq,fk,fo,{topology::work_v32,{},{},pages,lens,0,-1},opt,sc,cu);
    auto ptr=indptr.get(),items=info.get(),v=split.get(),l=logs.get();
    require(ptr.rank==1 && ptr.d[0]>=1 && p.pages<=INT_MAX/p.page,"invalid workers or cache extent");
    int count=records(items,8);
    auto dst=buffers(v,l,p.h);
    int dev=device(opt);
    validate(dev,opt.trusted_device_pointers,{v,l},{ptr,items});
    validate(dev,true,{out,opt.lse.get()},{v,l,ptr,items});
    validate(dev,true,{v,l},{q,kv,pages.get(),lens.get(),sc.q.get(),sc.kv.get(),sc.v.get(),sc.out.get()});
    if (ptr.d[0]==1) return;
    auto launch=[&]<class T,bool F=false>() {
        auto dispatch=[&]<int I,bool Aligned>() {
            int groups=1+(p.h-1)/(16*I);
            dim3 grid(ptr.d[0]-1,std::min(65535,groups),1+(groups-1)/65535);
            persistent<T,I,F,Aligned><<<grid,256,0,opt.stream>>>(p,static_cast<int*>(ptr.ptr),
                                                        static_cast<int*>(items.ptr),count,dst);
            return;
        };
        if ((uintptr_t(p.q)|uintptr_t(p.kv))%16) dispatch.template operator()<1,false>();
        // When even the fine grid fits in one round, expose more head
        // groups. Larger grids amortize one cache panel across 32 heads.
        else if (p.h>=32 && int64_t(ptr.d[0]-1)*(1+(p.h-1)/16)>cu)
            dispatch.template operator()<2,true>();
        else dispatch.template operator()<1,true>();
        return;
    };
#ifdef KITTENS_GFX938
    if (fk>=2) {
        if (fq==0) launch.template operator()<bf16,true>();
        else launch.template operator()<half,true>();
    } else
#endif
    if (fq==0) launch.template operator()<bf16>();
    else launch.template operator()<half>();
    HK_CHECK(hipGetLastError());
    return;
}

// One block per output tile/head. Iterate in map order, with no atomic sums.
template<int V>
__global__ __launch_bounds__(512/V) void reduce_work(args p,partials src,const int* ptr,
            const int* ranges,const int* offsets,int entries) {
#pragma clang fp contract(off)
    using pack=float __attribute__((ext_vector_type(V)));
    int tile=blockIdx.x/p.h,head=blockIdx.x%p.h,d=threadIdx.x*V;
    int s=ptr[tile],e=ptr[tile+1];
    if (s<0 || e<=s || e>entries) return; // unused slot, may already be a direct output
    int qs=ranges[size_t(tile)*2],qe=ranges[size_t(tile)*2+1];
    if (qs<0 || qe<=qs || qe>p.tq) return;
    for (int q=qs;q<qe;++q) {
        float top=-INFINITY,den=0.f;
        pack sum{};
        for (int j=s;j<e;++j) {
            int off=offsets[j];
            if (off<0 || off>src.tokens-(qe-qs)) continue;
            size_t row=size_t(off+(q-qs))*p.h+head;
            float z=src.logs[row];
            if (z==-INFINITY) continue;
#ifdef KITTENS_GFX938
            // A NaN sink on one partial must survive maxNum in the merge.
            if (__builtin_isnan(z)) den=z;
#endif
            float m=__builtin_fmaxf(top,z),a,w;
            weights(top,z,m,a,w);
            pack v;
            __builtin_memcpy(&v,src.values+row*512+d,sizeof(v));
            sum=sum*a+v*w;
            den=den*a+w;
            top=m;
        }
        int row=q*p.h+head;
#pragma unroll
        for (int i=0;i<V;++i) store(p,row,d+i,den ? sum[i]/den : 0.f);
        if (!d && p.lse) p.lse[lse_index(p,row)]=den ? top+logf(den) : -INFINITY;
    }
    return;
}

inline void execute_reduce(storage out,int fo,view<float> split,view<float> logs,
                view<int> ptr,view<int> ranges,view<int> offsets,options opt,view<float> scale={}) {
    auto v=split.get(),l=logs.get(),r=ptr.get(),f=ranges.get(),o=offsets.get(),a=scale.get();
    require(out.rank==3 && out.bytes && out.d[2]==512 && r.rank==1 && r.d[0]>=1 && o.rank==1 &&
            records(f,2)==r.d[0]-1,"invalid reduce shape");
    args p{};
    p.h=out.d[1]; p.tq=out.d[0]; p.packed=true; p.o=out.ptr; p.fo=fo;
    require(p.tq<=INT_MAX/p.h && r.d[0]-1<=INT_MAX/p.h,"reduce grid too large");
    require(!a.rank || (fo==2 && (a.matches({1}) || a.matches({p.h}))),"invalid output scale");
    require(!opt.workspace.get().rank && !opt.num_kv_splits,"unexpected workspace");
    p.so=static_cast<float*>(a.ptr); p.io=a.d[0]>1;
    set_lse(p,opt.lse.get(),opt.lse_order);
    auto src=buffers(v,l,p.h);
    int dev=device(opt);
    int cu=units(dev);
    validate(dev,opt.trusted_device_pointers,{out,opt.lse.get()},{v,l,r,f,o,a});
    if (r.d[0]==1) return;
    int blocks=(r.d[0]-1)*p.h;
    auto launch=[&]<int V>() {
        reduce_work<V><<<blocks,512/V,0,opt.stream>>>(p,src,static_cast<int*>(r.ptr),
            static_cast<int*>(f.ptr),static_cast<int*>(o.ptr),o.d[0]);
        return;
    };
    if (blocks<=cu) launch.template operator()<1>();
    else launch.template operator()<4>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail

template<detail::narrow T>
inline void launch_work_v32(view<T> q,view<T> kv,view<T> out,view<int> kv_page_indices,
        view<int> kv_last_page_lens,view<int> work_indptr,view<int> work_info_set,
        view<float> split_output={},view<float> split_lse={},options opt={}) {
    constexpr int f=std::is_same_v<T,kittens::half>;
    detail::execute_work(q.get(),kv.get(),out.get(),f,f,f,kv_page_indices,kv_last_page_lens,
                        work_indptr,work_info_set,split_output,split_lse,opt);
    return;
}

template<class T> requires (detail::narrow<T>
#ifdef KITTENS_GFX938
                            || std::is_same_v<T,kittens::fp8e4m3>
#endif
                            )
inline void reduce_work_splits(view<float> split_output,view<float> split_lse,view<T> out,
        view<int> reduce_indptr,view<int> reduce_final_map,view<int> reduce_partial_map,
        options opt={},view<float> out_scale={}) {
    constexpr int f=std::is_same_v<T,kittens::bf16> ? 0 : std::is_same_v<T,kittens::half> ? 1 : 2;
    detail::execute_reduce(out.get(),f,split_output,split_lse,reduce_indptr,reduce_final_map,
                           reduce_partial_map,opt,out_scale);
    return;
}
} // namespace hk_mla
