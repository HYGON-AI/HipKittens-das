// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "matrix.cuh"

namespace hk_mla::detail::decode {
using packet=unsigned short __attribute__((ext_vector_type(8)));
using duplet=unsigned __attribute__((ext_vector_type(2)));
#ifdef KITTENS_GFX936
constexpr bool native=true;
#else
constexpr bool native=false;
#endif

// A 16x32 panel holds 64 packets. The low three packet bits must
// distinguish both the row-major stores and the two matrix read patterns.
__device__ inline int swizzle(int t,int u) {
    return (16*u+t)^(2*u)^((t&8)>>2);
}

template<class T> __device__ inline auto piece(packet x,int i) {
    rt_base<T,row_l> v;
    __builtin_memcpy(v.data,reinterpret_cast<const byte*>(&x)+8*i,8);
    return v;
}

template<class T,bool Unaligned=false> __device__ inline packet wide(const T* x) {
    packet v;
    __builtin_memcpy(&v,__builtin_assume_aligned(x,Unaligned ? alignof(T) : 16),16);
    return v;
}

template<class T,bool Unaligned=false> __device__ inline auto narrow(const T* x) {
    rt_base<T,row_l> v;
    __builtin_memcpy(v.data,__builtin_assume_aligned(x,Unaligned ? alignof(T) : 8),8);
    return v;
}

template<class T> __device__ inline unsigned pack(float lo,float hi) {
    if constexpr (std::is_same_v<T,half>) return arch::fp16_pair_bits(lo,hi);
#ifdef KITTENS_GFX938
    return arch::bf16_pair_bits(lo,hi);
#else
    unsigned x=__float_as_uint(lo),y=__float_as_uint(hi);
    return ((x+0x7fff+((x>>16)&1))>>16)|((y+0x7fff+((y>>16)&1))&0xffff0000u);
#endif
}

template<class T> __device__ inline duplet expand(unsigned x,int fmt) {
    auto a=unpack(x,fmt);
    return duplet{pack<T>(a[0],a[1]),pack<T>(a[2],a[3])};
}

template<class T> __device__ inline packet expand8(const void* data,size_t pos,int fmt) {
    duplet x;
    __builtin_memcpy(&x,static_cast<const byte*>(data)+pos,8);
    return std::bit_cast<packet>(__builtin_shufflevector(expand<T>(x[0],fmt),expand<T>(x[1],fmt),0,1,2,3));
}

// Each wave fetches four contiguous 256 B spans (128 B for FP8) per
// vector instruction. Keep FP8 packed until the next iteration so the
// expansion does not force a wait before the current matrix products.
template<class T,bool Compressed,bool Work> struct batch {
    using block=std::conditional_t<Compressed,duplet,packet>;
    using tail=std::conditional_t<Compressed,unsigned,duplet>;
    block latent[4];
    tail rotary;
    unsigned valid;

    __device__ void fetch(const args& p,int rows,int wave,int l) {
        valid=unsigned(__ballot(rows>=0));
        auto locate=[&](int t) { return int(__builtin_amdgcn_ds_bpermute(t*4,rows)); };
        auto ptr=static_cast<const T*>(p.kv);
#pragma unroll
        for (int i=0;i<4;++i) {
            int row=locate(4*i+l/16);
            size_t pos=size_t(row)*576+wave*128+8*(l%16);
            if constexpr (Compressed) {
                if (row<0) latent[i]={};
                else __builtin_memcpy(&latent[i],static_cast<const byte*>(p.kv)+pos,8);
            } else latent[i]=row<0 ? packet{} : wide<T,Work>(ptr+pos);
        }
        int row=locate(wave*4+l/16);
        if (row<0) rotary={};
        else if constexpr (Compressed) {
            __builtin_memcpy(&rotary,static_cast<const byte*>(p.kv)+size_t(row)*576+512+4*(l%16),4);
        } else __builtin_memcpy(&rotary,ptr+size_t(row)*576+512+4*(l%16),8);
        return;
    }

    __device__ void stage(packet* sm,duplet* pe,int wave,int l,int fmt) const {
        // Rematerialize the scatter offsets instead of keeping them live
        // across the matrix products and the next global prefetch.
        asm volatile("" : "+v"(l));
        int g=l/4%4;
#pragma unroll
        for (int i=0;i<4;++i) {
            int t=4*i+l/16;
            auto& dst=sm[256*wave+64*g+(swizzle(t,l%4)^(g&1))];
            if constexpr (Compressed) {
                duplet a=expand<T>(latent[i][0],fmt),b=expand<T>(latent[i][1],fmt);
                dst=std::bit_cast<packet>(__builtin_shufflevector(a,b,0,1,2,3));
            } else dst=latent[i];
        }
        int t=wave*4+l/16;
        auto& dst=pe[t*16+((l%16)^t)];
        if constexpr (Compressed) dst=expand<T>(rotary,fmt);
        else dst=rotary;
        return;
    }
};

// Read four panels together. The hardware supplies even and odd columns
// in separate halves. The same data previously served as untransposed K.
__device__ inline void values(packet (&v)[4],const packet* sm,int l) {
    asm volatile("" : "+v"(l));
    auto addr=[&](int odd) { return unsigned(reinterpret_cast<uintptr_t>(
        sm+(swizzle(l/4,l%4)^odd))); };
    asm volatile(
        "ds_read_m32x16_b16_alt %0, %4\n\t"
        "ds_read_m32x16_b16_alt %1, %5 offset:1024\n\t"
        "ds_read_m32x16_b16_alt %2, %4 offset:2048\n\t"
        "ds_read_m32x16_b16_alt %3, %5 offset:3072\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(v[0]),"=&v"(v[1]),"=&v"(v[2]),"=&v"(v[3])
        : "v"(addr(0)),"v"(addr(1)):"memory");
    return;
}

template<class T>
__device__ inline duplet probabilities(F4 v,unsigned mask,float scale,
                                       float& top,float& den,float& mul) {
    int u=laneid()/16;
    float m=top;
#pragma unroll
    for (int s=0;s<4;++s) {
        float z=mask&(1u<<(4*u+s)) ? v[s]*scale : -INFINITY;
        m=__builtin_fmaxf(m,z);
        v[s]=z;
    }
    m=__builtin_fmaxf(m,arch::from_lane(m,laneid()^16));
    m=__builtin_fmaxf(m,arch::from_lane(m,laneid()^32));
    float safe=m==-INFINITY ? 0.f : m;
    mul=top==m ? 1.f : exp2_fast((top-safe)*1.4426950408889634f);
    top=m;
    float sum=0.f;
    duplet pr;
#pragma unroll
    for (int s=0;s<4;s+=2) {
        float x=weight(v[s],safe);
        float y=weight(v[s+1],safe);
        pr[s/2]=pack<T>(x,y);
        sum+=x+y;
    }
    den=den*mul+sum;
    return pr;
}

// Four waves split 512+64 columns. Each tile holds one or two groups of
// 16 heads. With two groups, waves 0 and 1 each own one online softmax.
template<class T,int I,bool General,bool Compressed,bool Work=false,bool Aligned=false>
__device__ __forceinline__ void tile(const args& p,const sequence& seq,int start,int n,
                                      float* partial_out=nullptr,float* partial_lse=nullptr) {
    static_assert(I==1 || I==2);
    static_assert(!Compressed || General);
    int w=__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    int l=laneid(),r=l%16,u=l/16;
    int chunks=n>start ? 1+(n-start-1)/16 : 0;
    int part=blockIdx.y;
    int first=General ? 0 : int(int64_t(chunks)*part/p.splits);
    int last=General ? chunks : int(int64_t(chunks)*(part+1)/p.splits);
    __shared__ packet sm[1024];
    __shared__ duplet pe[256];
    __shared__ F4 partial[I][I==2 ? 3 : 4][64];
    __shared__ float published[I][64];
    // An XOR rotates the local head order. Wave i keeps its own dot
    // product in registers and reads three peer products from LDS.
    auto index=[&](int i) { return i^(w&(I-1)); };
    int low[I],high[I];
    float scale[I];
    packet q[I][4];
    rt_base<T,row_l> rope[I];
    accumulator o[I][8]{};
    float top[I],den[I]{};
    batch<T,Compressed,Work && !Aligned> next;
    auto get=[&](int step) {
        if (step>=last) return -1;
        int token=step*16+r;
        if constexpr (General) return token<n-start ? int(seq.address(p,start+token)) : -1;
        return seq.table[min(token,n-1)>>p.shift];
    };
    auto resolve=[&](int id,int step) {
        if constexpr (General) return id;
        int token=step*16+r;
        return token<n && unsigned(id)<unsigned(p.pages)
            ? int((unsigned(id)<<p.shift)+unsigned(token&(p.page-1))) : -1;
    };
    int current=get(first),look=get(first+1);
    if (first<last) next.fetch(p,resolve(current,first),w,l);
#pragma unroll
    for (int i=0;i<I;++i) {
        top[i]=-INFINITY;
        int row=seq.base+min(index(i)*16+r,seq.count-1);
        if constexpr (General && !Work) {
            low[i]=seq.clip(seq.lo+row/p.h)-start;
            high[i]=seq.clip(seq.hi+row/p.h)-start;
        }
        scale[i]=p.scale;
        if constexpr (Compressed) scale[i]*=unit(p.sk)*(p.sq ? p.sq[(row%p.h)*p.iq] : 1.f);
        size_t pos=size_t(row)*576;
        if (Compressed && p.fq>=2) {
#pragma unroll
            for (int d=0;d<4;++d) q[i][d]=expand8<T>(p.q,pos+128*w+32*d+8*u,p.fq);
            unsigned x;
            __builtin_memcpy(&x,static_cast<const byte*>(p.q)+pos+512+16*w+4*u,4);
            duplet a=expand<T>(x,p.fq);
            __builtin_memcpy(rope[i].data,&a,8);
        } else {
            auto src=static_cast<const T*>(p.q)+pos;
#pragma unroll
            for (int d=0;d<4;++d) q[i][d]=wide<T,Work && !Aligned>(src+128*w+32*d+8*u);
            rope[i]=narrow<T,Work && !Aligned>(src+512+16*w+4*u);
        }
    }
#pragma unroll 1
    for (int step=first;step<last;++step) {
        unsigned mask=next.valid;
        next.stage(sm,pe,w,l,p.fk);
        __syncthreads();
        // Overlap the following panel and the next page lookup with MMAC.
        if (step+1<last) next.fetch(p,resolve(look,step+1),w,l);
        look=get(step+2);
        arch::schedule_boundary();
        // Native Q K^T on the older layout stores token 4*s+u at slot s.
        // Remap the physical row so both targets see token 4*u+s instead.
        int kr=native ? 4*(r%4)+r/4 : r;
        F4 dots[I];
#pragma unroll
        for (int i=0;i<I;++i) {
            accumulator acc{};
            auto& z=acc.tiles[0][0];
            auto update=[&](auto key,auto query) {
                if constexpr (native) mma_ABt_base(z,query,key,z);
                else mma_ABt_base(z,key,query,z);
                return;
            };
#pragma unroll
            for (int d=0;d<4;++d) {
                packet x=sm[256*w+64*d+(swizzle(kr,u)^(d&1))];
#pragma unroll
                for (int s=0;s<2;++s) update(piece<T>(x,s),piece<T>(q[i][d],s));
            }
            rt_base<T,row_l> y;
            duplet a=pe[16*kr+((4*w+u)^kr)];
            __builtin_memcpy(y.data,&a,8);
            update(y,rope[i]);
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
            if constexpr (General && !Work) {
                int a=min(16,max(0,low[0]-16*step));
                int b=min(16,max(0,high[0]-16*step));
                mask&=((1u<<b)-1)&~((1u<<a)-1);
            }
            pr[0]=probabilities<T>(v,mask,scale[0],top[0],den[0],mul[0]);
            if constexpr (I==2) {
                s[0][l]=F4{__uint_as_float(pr[0][0]),__uint_as_float(pr[0][1]),mul[0],den[0]};
                published[index(0)][l]=top[0];
            }
        }
        if constexpr (I==2) {
            __syncthreads();
#pragma unroll
            for (int i=0;i<I;++i) {
                auto x=partial[index(i)][0][l];
                pr[i]=duplet{__float_as_uint(x[0]),__float_as_uint(x[1])};
                mul[i]=x[2];
                den[i]=x[3];
                top[i]=published[index(i)][l];
            }
        }
#pragma unroll
        for (int i=0;i<I;++i)
#pragma unroll
            for (int d=0;d<8;++d)
#pragma unroll
                for (int s=0;s<4;++s) o[i][d].tiles[0][0].slot(s)*=mul[i];
        packet x[4];
        values(x,sm+256*w,l);
#pragma unroll
        for (int d=0;d<4;++d)
#pragma unroll
            for (int i=0;i<I;++i) {
                rt_base<T,col_l> prob;
                __builtin_memcpy(prob.data,&pr[i],8);
#pragma unroll
                for (int s=0;s<2;++s) {
                    auto& z=o[i][2*d+s].tiles[0][0];
                    auto v=piece<T>(x[d],s);
                    if constexpr (native) mma_ABt_base(z,prob,v,z);
                    else mma_ABt_base(z,v,prob,z);
                }
            }
        __syncthreads();
    }
    arch::schedule_boundary();
#pragma unroll
    for (int i=0;i<I;++i) {
        float sum=den[i]+arch::from_lane(den[i],l^16);
        sum+=arch::from_lane(sum,l^32);
        float inv=sum ? (Compressed ? unit(p.sv) : 1.f)/sum : 0.f;
        float z=sum ? top[i]+logf(sum) : -INFINITY;
        int lane=l;
        asm volatile("" : "+v"(lane));
        int h=index(i)*16+lane%16;
        if (h<seq.count) {
            int row=seq.base+h;
            size_t nrows=size_t(p.active_tq)*p.h;
            size_t pos=blockIdx.y*nrows+row;
            if (!w && lane<16) {
                if (Work && partial_lse) partial_lse[h]=z;
                else if (!Work && p.splits>1) p.part[pos]=z;
                else if (p.lse) p.lse[lse_index(p,row)]=z;
            }
#pragma unroll
            for (int d=0;d<4;++d)
#pragma unroll
                for (int s=0;s<4;++s) {
                    int col=128*w+32*d+2*(native ? 4*s+lane/16 : 4*(lane/16)+s);
                    float a=o[i][2*d].tiles[0][0].slot(s)*inv;
                    float bval=o[i][2*d+1].tiles[0][0].slot(s)*inv;
                    if constexpr (Work) {
                        if (partial_out) {
                            float2 xy{a,bval};
                            __builtin_memcpy(partial_out+size_t(h)*512+col,&xy,8);
                        } else {
                            store(p,row,col,a);
                            store(p,row,col+1,bval);
                        }
                    } else if (p.splits>1) {
                        float2 xy{a,bval};
                        __builtin_memcpy(p.part+nrows*p.splits+pos*512+col,&xy,8);
                    } else {
                        unsigned xy;
                        if constexpr (Compressed) xy=p.fo ? pack<half>(a,bval) : pack<bf16>(a,bval);
                        else xy=pack<T>(a,bval);
                        __builtin_memcpy(static_cast<byte*>(p.o)+size_t(row)*1024+2*col,&xy,4);
                    }
                }
        }
    }
    return;
}

template<class T,int I,bool General=false,bool Compressed=false>
__global__ __launch_bounds__(256,General ? 1 : 2/I) void forward(args p) {
    constexpr int M=16*I;
    sequence seq;
    int start=0,n=0;
    if constexpr (General) {
        if (!seq.init<M>(p)) return;
        seq.range<16>(p,start,n);
    } else {
        if (!seq.single<M>(p)) return;
        n=seq.nk;
    }
    tile<T,I,General,Compressed>(p,seq,start,n);
    return;
}
} // namespace hk_mla::detail::decode
