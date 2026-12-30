// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "MLA v4.0 requires KITTENS_GFX938"
#else
#include "kernel.cuh"

namespace hk_mla {
inline options defaults_v40() {
    options opt;
    opt.scale=1.f/std::sqrt(512.f);
    return opt;
}

namespace detail::v40 {
using decode::duplet;
using decode::packet;
using decode::swizzle;

struct extra {
    const bf16 *qr,*kr;
    const float* sink;
};

// The last two exponents occupy just bytes 460 and 461. Keep this a
// halfword load even on a fully aligned record. No payload follows it.
__device__ inline unsigned exponents(const byte* record,int w) {
    if (w==3) {
        unsigned short last;
        __builtin_memcpy(&last,__builtin_assume_aligned(record+460,2),2);
        return last;
    }
    unsigned bits;
    __builtin_memcpy(&bits,__builtin_assume_aligned(record+448+4*w,4),4);
    return bits;
}

__device__ inline float exponent(unsigned b) {
    unsigned s;
    asm volatile("v_lshlrev_b32 %0, 23, %1" : "=v"(s) : "v"(b));
    return __uint_as_float(s);
}

__device__ inline duplet scaled(unsigned bits,float scale) {
    F4 v=unpack(bits,2)*scale;
    return duplet{decode::pack<bf16>(v[0],v[1]),decode::pack<bf16>(v[2],v[3])};
}

__device__ inline packet expand(duplet x,unsigned b) {
    float f=exponent(b);
    auto a=scaled(x[0],f),c=scaled(x[1],f);
    return std::bit_cast<packet>(__builtin_shufflevector(a,c,0,1,2,3));
}

__device__ inline duplet raw(const byte* src) {
    duplet v;
    __builtin_memcpy(&v,__builtin_assume_aligned(src,8),8);
    return v;
}

// A sink is a zero value with one unscaled logit. Fold it after reducing
// the real denominator, so a four-way lane sum cannot replicate the sink.
__device__ inline float normalize(float top,float sum,float sink,float& lse) {
    if (__builtin_isnan(sink)) { lse=sink; return sink; }
    float a=1.f;
    if (sink!=-INFINITY) {
        float m=__builtin_fmaxf(top,sink),w;
        weights(top,sink,m,a,w);
        sum=sum*a+w;
        top=m;
    }
    lse=sum ? top+logf(sum) : -INFINITY;
    return sum ? a/sum : 0.f;
}

struct panel {
    duplet data[4];
    packet rope[4];
    unsigned scales,valid;

    // On wave 3 use lanes 0..31 for NoPE and 32..63 for RoPE. This
    // keeps all 16 exponent source lanes active during the NoPE shuffle.
    __device__ static int token(int w,unsigned l) { return w==3 ? (l/8)%4 : l/16; }

    __device__ void fetch(const args& p,extra x,int rows,int w,int l) {
        valid=unsigned(__ballot(rows>=0));
        auto k=static_cast<const byte*>(p.kv);
        int row[4];
#pragma unroll
        for (int i=0;i<4;++i)
            row[i]=int(__builtin_amdgcn_ds_bpermute(4*(4*i+token(w,l)),rows));
        scales=l<16 && rows>=0 ? exponents(k+size_t(rows)*512,w) : 0;
        if (w==3 && l>=32) {
#pragma unroll
            for (int i=0;i<4;++i) {
                rope[i]=row[i]<0 ? packet{} : decode::wide(x.kr+size_t(row[i])*64+8*(l%8));
            }
        } else {
            int col=w*128+8*(w==3 ? l%8 : l%16);
#pragma unroll
            for (int i=0;i<4;++i)
                data[i]=row[i]<0 ? duplet{} : raw(k+size_t(row[i])*512+col);
        }
        return;
    }

    __device__ void stage(packet* sm,int w,int l) const {
        asm volatile("" : "+v"(l));
        unsigned lane=l;
        int r=token(w,lane);
        int g=w==3 ? 2*(lane/32)+(lane/4)%2 : (lane/4)%4;
        int base=swizzle(r,lane%4)^(g&1);
        packet* dest=sm+256*w+64*g;
        if (w==3 && l>=32) {
#pragma unroll
            for (int i=0;i<4;++i)
                dest[base^swizzle(4*i,0)]=rope[i];
        } else {
            unsigned s[4];
#pragma unroll
            for (int i=0;i<4;++i)
                s[i]=__builtin_amdgcn_ds_bpermute(4*(4*i+r),scales);
#pragma unroll
            for (int i=0;i<4;++i)
                dest[base^swizzle(4*i,0)]=expand(data[i],(s[i]>>(8*g))&255);
        }
        return;
    }
};

template<int I,bool Work,bool Double=false>
__device__ __forceinline__ void tile(const args& p,extra x,const sequence& seq,int start,int n,
                                     float* partial_out=nullptr,float* partial_lse=nullptr) {
    static_assert(I==1 || I==2);
    int w=__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    int l=laneid(),r=l%16,u=l/16;
    int last=n>start ? 1+(n-start-1)/16 : 0;
    __shared__ packet pages[Double ? 2 : 1][1024];
    __shared__ F4 partial[I][I==2 ? 3 : 4][64];
    auto index=[&](int i) { return i^(w&(I-1)); };
    int low[I],high[I];
    packet q[I][4];
    accumulator o[I][8]{};
    float top[I],den[I]{};
    panel next;
    // Keep page IDs raw until consumption. The next lookup can stay
    // outstanding while the current panel issues its payload loads.
    auto get=[&](int step) {
        if (l>=16 || step>=last || step*16+l>=n-start) return -1;
        return seq.table[(start+step*16+l)>>p.shift];
    };
    auto locate=[&](int id,int step) {
        if (unsigned(id)>=unsigned(p.pages)) return -1;
        return (id<<p.shift)|((start+step*16+l)&(p.page-1));
    };
    int current=get(0),look=get(1);
    if (last) next.fetch(p,x,locate(current,0),w,l);
#pragma unroll
    for (int i=0;i<I;++i) {
        top[i]=-INFINITY;
        int row=seq.base+min(index(i)*16+r,seq.count-1);
        if constexpr (!Work) {
            low[i]=seq.clip(seq.lo+row/p.h)-start;
            high[i]=seq.clip(seq.hi+row/p.h)-start;
        }
        auto src=static_cast<const byte*>(p.q)+size_t(row)*512;
        unsigned s=exponents(src,w);
#pragma unroll
        for (int d=0;d<4;++d) {
            if (w==3 && d>=2) q[i][d]=decode::wide(x.qr+size_t(row)*64+32*(d-2)+8*u);
            else q[i][d]=expand(raw(src+128*w+32*d+8*u),(s>>(8*d))&255);
        }
    }
    if constexpr (Double) if (last) next.stage(pages[0],w,l);
#pragma unroll 1
    for (int step=0;step<last;++step) {
        packet* sm=pages[Double ? step&1 : 0];
        unsigned mask=next.valid;
        if constexpr (!Double) next.stage(sm,w,l);
        __syncthreads();
        int row=locate(look,step+1);
        look=get(step+2);
        if (step+1<last) next.fetch(p,x,row,w,l);
        arch::schedule_boundary();
        F4 dots[I];
#pragma unroll
        for (int i=0;i<I;++i) {
            accumulator acc{};
            auto& z=acc.tiles[0][0];
#pragma unroll
            for (int d=0;d<4;++d) {
                packet key=sm[256*w+64*d+(swizzle(r,u)^(d&1))];
#pragma unroll
                for (int s=0;s<2;++s)
                    mma_ABt_base(z,decode::piece<bf16>(key,s),decode::piece<bf16>(q[i][d],s),z);
            }
            dots[i]=std::bit_cast<F4>(z.data);
            if constexpr (I==2) {
                int slot=(w^index(i))-1;
                if (slot>=0) partial[index(i)][slot][l]=dots[i];
            } else partial[0][w][l]=dots[i];
        }
        __syncthreads();
        duplet pr[I];
        float mul[I];
        if (I==1 || w<I) {
            auto& s=partial[index(0)];
            F4 v=dots[0];
            if constexpr (I==1) v=s[3][l];
            v=(v+s[0][l])+(s[1][l]+s[2][l]);
            if constexpr (!Work) {
                int a=min(16,max(0,low[0]-16*step));
                int b=min(16,max(0,high[0]-16*step));
                mask&=((1u<<b)-1)&~((1u<<a)-1);
            }
            pr[0]=decode::probabilities<bf16>(v,mask,p.scale,top[0],den[0],mul[0]);
            if constexpr (I==2) {
                s[0][l]=F4{__uint_as_float(pr[0][0]),__uint_as_float(pr[0][1]),mul[0],0.f};
            }
        }
        if constexpr (I==2) {
            __syncthreads();
#pragma unroll
            for (int i=0;i<I;++i) {
                auto x=partial[index(i)][0][l];
                pr[i]=duplet{__float_as_uint(x[0]),__float_as_uint(x[1])};
                mul[i]=x[2];
            }
        }
#pragma unroll
        for (int i=0;i<I;++i)
#pragma unroll
            for (int d=0;d<8;++d)
#pragma unroll
                for (int s=0;s<4;++s) o[i][d].tiles[0][0].slot(s)*=mul[i];
        if constexpr (Double) if (step+1<last) next.stage(pages[(step+1)&1],w,l);
        packet val[4];
        decode::values(val,sm+256*w,l);
#pragma unroll
        for (int d=0;d<4;++d)
#pragma unroll
            for (int i=0;i<I;++i) {
                rt_base<bf16,col_l> prob;
                __builtin_memcpy(prob.data,&pr[i],8);
#pragma unroll
                for (int s=0;s<2;++s) {
                    auto& z=o[i][2*d+s].tiles[0][0];
                    auto v=decode::piece<bf16>(val[d],s);
                    mma_ABt_base(z,v,prob,z);
                }
            }
        if constexpr (!Double) __syncthreads();
    }
    arch::schedule_boundary();
    if constexpr (I==2) {
        // Waves 0 and 1 own the running statistics. The probability
        // broadcast uses slot 0, leaving slot 1 free for the final state.
        if (w<2) partial[w][1][l]=F4{top[0],den[0],0.f,0.f};
        __syncthreads();
#pragma unroll
        for (int i=0;i<I;++i) {
            auto stats=partial[index(i)][1][l];
            top[i]=stats[0];
            den[i]=stats[1];
        }
    }
#pragma unroll
    for (int i=0;i<I;++i) {
        float sum=den[i]+arch::from_lane(den[i],l^16);
        sum+=arch::from_lane(sum,l^32);
        int lane=l;
        asm volatile("" : "+v"(lane));
        int h=index(i)*16+lane%16;
        if (h<seq.count) {
            int row=seq.base+h;
            float z;
            float inv=normalize(top[i],sum,x.sink ? x.sink[row%p.h] : -INFINITY,z);
            size_t nrows=size_t(p.active_tq)*p.h;
            size_t pos=blockIdx.y*nrows+row;
            float* dst=nullptr;
            if constexpr (Work) {
                if (partial_out) dst=partial_out+size_t(h)*512;
            } else if (p.splits>1) dst=p.part+nrows*p.splits+pos*512;
            if (!w && lane<16) {
                if (Work && partial_lse) partial_lse[h]=z;
                else if (!Work && p.splits>1) p.part[pos]=z;
                else if (p.lse) p.lse[lse_index(p,row)]=z;
            }
#pragma unroll
            for (int d=0;d<4;++d)
#pragma unroll
                for (int s=0;s<4;++s) {
                    int col=128*w+32*d+2*(4*(lane/16)+s);
                    float a=o[i][2*d].tiles[0][0].slot(s)*inv;
                    float bval=o[i][2*d+1].tiles[0][0].slot(s)*inv;
                    if (dst) {
                        float2 xy{a,bval};
                        __builtin_memcpy(dst+col,&xy,8);
                    } else {
                        unsigned xy=decode::pack<bf16>(a,bval);
                        auto base=static_cast<byte*>(__builtin_assume_aligned(p.o,16));
                        __builtin_memcpy(base+size_t(row)*1024+2*col,&xy,4);
                    }
                }
        }
    }
    return;
}

// The scalar-aligned fallback assigns eight adjacent components per lane.
// Lanes 56..63 never address the NoPE record.
__device__ inline void vector8(const void* src,const bf16* rope,size_t row,F4& a,F4& b) {
    int l=laneid();
    if (l>=56) {
        size_t off=row*64+8*(l-56);
        a=read4(rope,off,0);
        b=read4(rope,off+4,0);
    } else {
        auto k=static_cast<const byte*>(src)+row*512;
        float scale=exponent(k[448+l/4]);
        a=read4(k,l*8,2)*scale;
        b=read4(k,l*8+4,2)*scale;
    }
    return;
}

template<bool Work>
__device__ inline void stream_v40(const args& p,extra x,const sequence& seq,int first,int end,
                                   float* values=nullptr,float* logs=nullptr) {
    int l=laneid(),row=seq.base;
    F4 qa,qb,oa{},ob{};
    vector8(p.q,x.qr,row,qa,qb);
    float top=-INFINITY,den=0.f;
    for (int t=first;t<end;++t) {
        int64_t id=seq.address(p,t);
        if (id<0) continue;
        F4 a,b;
        vector8(p.kv,x.kr,id,a,b);
        float dot=0.f;
#pragma unroll
        for (int i=0;i<4;++i) dot+=qa[i]*a[i]+qb[i]*b[i];
        float z=dot_sum(dot)*p.scale;
        if (z==-INFINITY) continue;
        float m=__builtin_fmaxf(top,z),u,w;
        weights(top,z,m,u,w);
        den=den*u+w;
        top=m;
        oa=oa*u+a*w;
        ob=ob*u+b*w;
    }
    float z;
    float mul=normalize(top,den,x.sink ? x.sink[row%p.h] : -INFINITY,z);
    if (Work && logs && !l) *logs=z;
#pragma unroll
    for (int j=0;j<8;++j) {
        int d=8*l+j;
        float v=(j<4 ? oa[j%4] : ob[j%4])*mul;
        if constexpr (!Work) finish(p,row,d,v,z);
        else if (values) values[d]=v;
        else output(p,row,d,v,z);
    }
    return;
}

template<int I,bool Double=false>
__global__ __launch_bounds__(I ? 256 : 64,1) void forward(args p,extra x) {
    sequence seq;
    if (!seq.init<I ? I*16 : 1>(p)) return;
    int first,end;
    seq.range<I ? 16 : 1>(p,first,end);
    if (int(blockIdx.y)+1!=p.splits) x.sink=nullptr;
    if constexpr (I) tile<I,false,Double>(p,x,seq,first,end);
    else stream_v40<false>(p,x,seq,first,end);
    return;
}

template<int I>
__global__ __launch_bounds__(I ? 256 : 64,1) void persistent(args p,extra x,const int* indptr,
                                                  const int* info,int works,partials dst) {
    // Keep the page metadata in vector registers across work items.
    // Two head tiles already carry 64 output registers. Leave the uniform
    // tensor bases to the scalar allocator in that specialization.
    auto pin=[&]() {
        asm volatile("" : "+v"(p.page), "+v"(p.scale), "+v"(p.b), "+v"(p.hi));
        asm volatile("" : "+v"(p.length), "+v"(p.table), "+v"(dst.values), "+v"(dst.logs),
                          "+v"(info), "+v"(p.tq), "+v"(p.h), "+v"(p.tk), "+v"(p.pages));
        if constexpr (I!=2)
            asm volatile("" : "+v"(p.q), "+v"(p.kv), "+v"(p.o), "+v"(p.lse),
                              "+v"(x.qr), "+v"(x.kr), "+v"(x.sink));
        p.fo=0;
    };
    pin();
    constexpr int M=I ? 16*I : 1;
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
        extra fields=x;
        if (part>=0 && offset!=0) fields.sink=nullptr;
        auto v=part<0 ? nullptr : dst.values+row*512;
        auto z=part<0 ? nullptr : dst.logs+row;
        if constexpr (I) tile<I,true>(p,fields,seq,0,stop,v,z);
        else stream_v40<true>(p,fields,seq,0,stop,v,z);
        __syncthreads();
    }
    return;
}

struct inputs {
    view<fp8e4m3> q;
    view<bf16> qr;
    view<fp8e4m3> k;
    view<bf16> kr,out;
    view<float> sink;

    args setup(index idx,options opt,extra& x,int& cu) const {
        auto p=prepare(q.get(),k.get(),out.get(),2,2,0,idx,opt,{},cu,512);
        require(qr.get().matches({p.tq,p.h,64}) &&
                (kr.get().matches({p.pages,p.page,64}) || kr.get().matches({p.pages,p.page,1,64})),
                "invalid v4.0 RoPE shape");
        require(!sink.get().rank || sink.get().matches({p.h}),"expected attn_sink [H]");
        validate(device(opt),opt.trusted_device_pointers,{},{qr.get(),kr.get(),sink.get()});
        validate(0,true,{out.get(),opt.lse.get(),opt.workspace.get()},{qr.get(),kr.get(),sink.get()});
        x={static_cast<const bf16*>(qr.get().ptr),static_cast<const bf16*>(kr.get().ptr),
           static_cast<const float*>(sink.get().ptr)};
        return p;
    }

    bool tiled(const args& p) const {
        return p.h>=8 && p.nk>8 && p.shift>=0 && p.pages<=INT_MAX/p.page &&
            (uintptr_t(p.q)|uintptr_t(p.kv)|uintptr_t(qr.get().ptr)|uintptr_t(kr.get().ptr)|
             uintptr_t(p.o))%16==0;
    }
};

inline void csr(inputs in,index idx,options opt) {
    extra x;
    int cu;
    args p=in.setup(idx,opt,x,cu);
    int hint=idx.max_k<0 ? int(std::min<int64_t>(INT_MAX,int64_t(p.tk)*p.page/p.b)) : p.nk;
    auto ws=opt.workspace.get();
    hipStreamCaptureStatus status{};
    if (!ws.rank) HK_CHECK(hipStreamIsCapturing(opt.stream,&status));
    // Packed grids include one search slot per batch. Estimate useful
    // CTAs from query capacity instead of counting the empty slots.
    auto tiles=[&](int height) {
        return p.nq==1 ? blocks(p,height) : 1+(p.active_tq*p.h-1)/height;
    };
    int available=ws.rank ? int(std::min<size_t>(64,ws.bytes/slice_bytes(p))) : bounded_splits(p,64);
    int limit=std::clamp(opt.num_kv_splits ? opt.num_kv_splits : hint/64,1,64);
    if (status!=hipStreamCaptureStatusNone) limit=1;
    limit=std::max(1,std::min(limit,available));
    int m=in.tiled(p) ? 16 : 1;
    if (m==16 && int64_t(p.h)*p.nq>=32 && int64_t(tiles(32))*limit>=cu) m=32;
    int n=blocks(p,m);
    std::optional<split_lease> lease;
    if (status==hipStreamCaptureStatusNone) {
        int jobs=tiles(m);
        // Fill whole CU rounds. Prefer a second round for longer scans
        // when the cost of the ordered join is small relative to the scan.
        int rounds=hint>=1024 || jobs>cu/2 ? 2 : 1;
        int target=rounds*cu/jobs;
        int balance=int(std::sqrt(double(hint)/2.0));
        int count=opt.num_kv_splits ? limit : std::min({target,limit,balance});
        p.splits=std::clamp(count,1,64);
        if (ws.rank) p.part=static_cast<float*>(ws.ptr);
        else if (p.splits>1) {
            lease.emplace(opt.stream,slice_bytes(p)*p.splits);
            p.part=lease->data();
        }
    }
    dim3 grid(n,p.splits);
    if (m==32) forward<2><<<grid,256,0,opt.stream>>>(p,x);
    else if (m==16) forward<1><<<grid,256,0,opt.stream>>>(p,x);
    else forward<0><<<grid,64,0,opt.stream>>>(p,x);
    HK_CHECK(hipGetLastError());
    if (p.splits>1) {
        if (p.nq==1 && p.b<=65535) {
            dim3 jobs(p.h,p.b);
            if (p.active_tq*p.h<=cu) join_single<1><<<jobs,512,0,opt.stream>>>(p);
            else join_single<4><<<jobs,128,0,opt.stream>>>(p);
        } else join_parts<512><<<p.h*p.active_tq,512,0,opt.stream>>>(p);
        HK_CHECK(hipGetLastError());
    }
    if (lease) lease->release();
    return;
}

inline void work(inputs in,index idx,view<int> indptr,view<int> info,
                 view<float> split,view<float> logs,options opt) {
    require(!opt.workspace.get().rank && !opt.num_kv_splits && opt.window_left<0 &&
            opt.window_right<0,"the work list owns partitioning and masking");
    extra x;
    int cu;
    args p=in.setup(idx,opt,x,cu);
    auto ptr=indptr.get(),items=info.get(),v=split.get(),l=logs.get();
    require(ptr.rank==1 && ptr.d[0]>=1,"invalid workers");
    int count=records(items,8);
    auto dst=buffers(v,l,p.h);
    validate(device(opt),opt.trusted_device_pointers,{v,l},{ptr,items});
    validate(0,true,{in.out.get(),opt.lse.get()},{v,l,ptr,items});
    validate(0,true,{v,l},{in.q.get(),in.k.get(),in.qr.get(),in.kr.get(),in.sink.get(),
                           idx.table.get(),idx.length.get()});
    if (ptr.d[0]==1) return;
    auto launch=[&]<int I>() {
        int groups=1+(p.h-1)/(I ? 16*I : 1);
        dim3 grid(ptr.d[0]-1,std::min(65535,groups),1+(groups-1)/65535);
        persistent<I><<<grid,I ? 256 : 64,0,opt.stream>>>(p,x,static_cast<int*>(ptr.ptr),
                                                         static_cast<int*>(items.ptr),count,dst);
        return;
    };
    // With workers already split by the caller, use two head tiles per
    // CTA once the 16-head grid exceeds one CU round.
    if (!in.tiled(p)) launch.template operator()<0>();
    else if (p.h>=32 && int64_t(ptr.d[0]-1)*(1+(p.h-1)/16)>cu) launch.template operator()<2>();
    else launch.template operator()<1>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail::v40

inline void launch_paged_csr_v40(view<kittens::fp8e4m3> query_nope,view<kittens::bf16> query_rope,
        view<kittens::fp8e4m3> kv_nope,view<kittens::bf16> kv_rope,view<kittens::bf16> out,
        view<int> qo_indptr,view<int> kv_indptr,view<int> kv_page_indices,view<int> kv_last_page_lens,
        int max_seqlen_q,int max_seqlen_k=-1,view<float> attn_sink={},options opt=defaults_v40()) {
    detail::v40::csr({query_nope,query_rope,kv_nope,kv_rope,out,attn_sink},
        {detail::topology::paged_csr,qo_indptr,kv_indptr,kv_page_indices,kv_last_page_lens,
         max_seqlen_q,max_seqlen_k},opt);
    return;
}

inline void launch_work_v40(view<kittens::fp8e4m3> query_nope,view<kittens::bf16> query_rope,
        view<kittens::fp8e4m3> kv_nope,view<kittens::bf16> kv_rope,view<kittens::bf16> out,
        view<int> kv_page_indices,view<int> kv_last_page_lens,view<int> work_indptr,
        view<int> work_info_set,view<float> split_output={},view<float> split_lse={},
        view<float> attn_sink={},options opt=defaults_v40()) {
    detail::v40::work({query_nope,query_rope,kv_nope,kv_rope,out,attn_sink},
        {detail::topology::work_v32,{},{},kv_page_indices,kv_last_page_lens,0,-1},
        work_indptr,work_info_set,split_output,split_lse,opt);
    return;
}
} // namespace hk_mla
#endif
