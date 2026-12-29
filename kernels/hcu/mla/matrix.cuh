// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "stream.cuh"

namespace hk_mla::detail {
using accumulator=rt_fl<16,16,kittens::detail::acc_layout>;

// For a lane written as three base-4 digits (q,b,a), both the key
// transpose and the native accumulator rotation move a low digit to q.
// A direct gather aliases two different source lanes on the same bank.
// X(q,b,a) = (q,b XOR q,a) is an involution. The two gathers below
// address distinct banks in each half-wave and compose to the desired map.
__device__ inline unsigned exchange(unsigned value,int src) {
    auto x=[](int lane) { return lane^((lane>>4)<<2); };
    auto word=arch::shuffle_word(value,x(laneid()));
    return arch::shuffle_word(word,x(src));
}

__device__ inline rt_fl<16,16,col_l> columns(const accumulator& x) {
#ifdef KITTENS_GFX936
    rt_fl<16,16,col_l> y;
    int l=laneid(),a=l&3,b=(l>>2)&3,q=l>>4;
    const auto& v=x.tiles[0][0];
    // Output slot s wants native slot b at source lane (a,q,s).
    // Lane (q,b,a) in the source chooses slot a XOR pass.
    const float x0=(a&1) ? v.slot(1) : v.slot(0);
    const float x1=(a&1) ? v.slot(0) : v.slot(1);
    const float x2=(a&1) ? v.slot(3) : v.slot(2);
    const float x3=(a&1) ? v.slot(2) : v.slot(3);
    auto get=[&](float val,int pass) {
        return __uint_as_float(exchange(__float_as_uint(val),16*a+4*q+(b^pass)));
    };
    float t0=get((a&2) ? x2 : x0,0),t1=get((a&2) ? x3 : x1,1);
    float t2=get((a&2) ? x0 : x2,2),t3=get((a&2) ? x1 : x3,3);
    float u0=(b&2) ? t2 : t0,u1=(b&2) ? t3 : t1;
    float u2=(b&2) ? t0 : t2,u3=(b&2) ? t1 : t3;
    auto& dst=y.tiles[0][0];
    dst.slot(0)=(b&1) ? u1 : u0;
    dst.slot(1)=(b&1) ? u0 : u1;
    dst.slot(2)=(b&1) ? u3 : u2;
    dst.slot(3)=(b&1) ? u2 : u3;
    return y;
#else
    return x;
#endif
}

template<class T>
__device__ inline rt_base<T,col_l> value_columns(const rt_base<T,row_l>& x) {
    int l=laneid(),a=l&3,base=((l&12)<<2)|((l>>4)<<2);
    auto pair=[&](int i) {
        unsigned v=std::bit_cast<uint16_t>(x.slot(i)) |
                   (unsigned(std::bit_cast<uint16_t>(x.slot(i+1)))<<16);
        unsigned peer=arch::swap_neighbor_lanes(v);
        return a&1 ? (v&0xffff0000u)|(peer>>16) : (v&0xffffu)|(peer<<16);
    };
    auto lo=pair(0),hi=pair(2);
    unsigned p=exchange(a&2 ? hi : lo,base|a);
    unsigned q=exchange(a&2 ? lo : hi,base|(a^2));
    rt_base<T,col_l> dst;
    auto store=[&](int i,unsigned u) {
        dst.slot(i)=std::bit_cast<T>(uint16_t(u));
        dst.slot(i+1)=std::bit_cast<T>(uint16_t(u>>16));
        return;
    };
    store(0,a&2 ? q : p);
    store(2,a&2 ? p : q);
    return dst;
}

template<class T> __device__ inline rt_base<T,row_l> fragment(const void* ptr,size_t pos,int fmt) {
    rt_base<T,row_l> x;
#ifdef KITTENS_GFX938
    if (fmt>=2) {
        auto v=read4(ptr,pos,fmt);
#pragma unroll
        for (int s=0;s<4;++s) x.slot(s)=base_types::convertor<T,float>::convert(v[s]);
        return x;
    }
#else
    (void)fmt;
#endif
    __builtin_memcpy(x.data,static_cast<const T*>(ptr)+pos,8);
    return x;
}

template<class T,int W,bool Native> struct panel {
    static constexpr int count=36/W;
    rt_base<T,row_l> data[count];

    __device__ void load(const void* ptr,int64_t row,int fmt,int w,int u) {
#pragma unroll
        for (int d=0;d<count;++d) {
            int col=(d<32/W ? w*(32/W)+d : 32+w*(4/W)+d-32/W)*16+4*u;
            data[d]=row<0 ? rt_base<T,row_l>{} : fragment<T>(ptr,size_t(row)*576+col,fmt);
        }
        return;
    }
    __device__ void dot(accumulator& a,const panel& q,const args&) const {
        auto& x=a.tiles[0][0];
#pragma unroll
        for (int d=0;d<count;++d) mma_ABt_base(x,data[d],q.data[d],x);
        return;
    }
    __device__ auto value(int d,int) const { return data[d]; }
};

#ifdef KITTENS_GFX938
// Four 32-wide latent blocks per wave. Waves zero and one own the two
// rotary blocks. Expand each resident FP8 key pack only for the value MMAC.
template<> struct panel<half,4,true> {
    arch::i32x2 data[5];
    __device__ void load(const void* ptr,int64_t row,int,int w,int u) {
#pragma unroll
        for (int d=0;d<5;++d) {
            int col=(d==4 ? 512+w*32 : w*128+d*32)+8*u;
            data[d]={};
            if (row>=0 && col<576)
                __builtin_memcpy(&data[d],static_cast<const byte*>(ptr)+size_t(row)*576+col,8);
        }
        return;
    }
    template<class K,class Q> __device__ F4 product(const panel& q) const {
        F4 a{};
#pragma unroll
        for (int d=0;d<5;++d) a=arch::mmac_fp8<K,Q>(data[d],q.data[d],a);
        return a;
    }
    __device__ void dot(accumulator& a,const panel& q,const args& p) const {
        auto v=p.fk==2 ? (p.fq==2 ? product<fp8e4m3,fp8e4m3>(q) : product<fp8e4m3,bf8>(q))
                       : (p.fq==2 ? product<bf8,fp8e4m3>(q) : product<bf8,bf8>(q));
        __builtin_memcpy(a.tiles[0][0].data,&v,16);
        return;
    }
    __device__ auto value(int d,int fmt) const {
        int u=laneid()/16,src=laneid()%16+16*(2*(d%2)+u/2);
        auto lo=arch::shuffle_word(data[d/2][0],src),hi=arch::shuffle_word(data[d/2][1],src);
        F4 v=unpack(u%2 ? hi : lo,fmt);
        rt_base<half,row_l> a;
#pragma unroll
        for (int s=0;s<4;++s) a.slot(s)=__float2half_rn(v[s]);
        return a;
    }
};
#endif

// Split the latent dimension, never split K from V. Each wave retains its
// slice of the query and the current cache panel. Only scores cross waves.
template<class T,int M,int K,int Waves=4,bool Native=false>
__global__ __launch_bounds__(Waves*64,1) void matrix_forward(args p) {
    static_assert(M%16==0 && K%16==0 && (Waves==4 || Waves==1));
    constexpr int I=M/16,J=K/16,D=32/Waves;
    int w=__builtin_amdgcn_readfirstlane(threadIdx.x/64),l=laneid(),r=l%16,u=l/16;
    // Do not keep the epilogue addresses in scalar registers across the tile loop.
    asm volatile("" : "+v"(p.o), "+v"(p.lse), "+v"(p.part), "+v"(p.so));
    sequence seq;
    if (!seq.init<M>(p)) return;
    int first,end;
    seq.range<K>(p,first,end);
    asm volatile("" : "+v"(p.active_tq), "+v"(p.tq), "+v"(p.fo), "+v"(p.io), "+v"(p.sv), "+v"(p.splits));
    panel<T,Waves,Native> query[I];
    accumulator o[I][D]{};
    float top[I],den[I]{},scale[I];
    int low[I],high[I];
    auto col=[&](int d) { return (w*D+d)*16+4*u; };
#pragma unroll
    for (int i=0;i<I;++i) {
        int row=seq.base+min(i*16+r,seq.count-1);
        query[i].load(p.q,row,p.fq,w,u);
        top[i]=-INFINITY;
        scale[i]=p.scale*unit(p.sk)*(p.sq ? p.sq[(row%p.h)*p.iq] : 1.f);
        low[i]=seq.clip(seq.lo+row/p.h);
        high[i]=seq.clip(seq.hi+row/p.h);
    }
    __shared__ F4 partial[Waves][J][I][64];
    // Start the following page lookup before the current tile's two
    // products. Keep the token test ahead of any page-table access.
    auto lookup=[&](int base,int j) -> int64_t {
        int k=16*j+r;
        return k<end-base ? seq.address(p,base+k) : -1;
    };
    int64_t rows[J];
#pragma unroll
    for (int j=0;j<J;++j) rows[j]=lookup(first,j);
#pragma unroll 1
    for (int base=first;base<end;base+=min(K,end-base)) {
        panel<T,Waves,Native> key[J];
        unsigned valid[J];
#pragma unroll
        for (int j=0;j<J;++j) {
            int64_t id=rows[j];
            rows[j]=lookup(base+min(K,end-base),j);
            valid[j]=unsigned(__ballot(id>=0));
            key[j].load(p.kv,id,p.fk,w,u);
        }
        F4 z[J][I];
#pragma unroll
        for (int j=0;j<J;++j)
#pragma unroll
            for (int i=0;i<I;++i) {
                accumulator a{};
                key[j].dot(a,query[i],p);
                z[j][i]=std::bit_cast<F4>(columns(a).tiles[0][0].data);
                if constexpr (Waves>1) partial[w][j][i][l]=z[j][i];
            }
        if constexpr (Waves>1) {
            __syncthreads();
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int i=0;i<I;++i) {
                    F4 a=partial[0][j][i][l]+partial[1][j][i][l];
                    F4 b=partial[2][j][i][l]+partial[3][j][i][l];
                    z[j][i]=a+b;
                }
            __syncthreads();
        }
        rt_base<T,col_l> prob[J][I];
#pragma unroll
        for (int i=0;i<I;++i) {
            float m=top[i];
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int s=0;s<4;++s) {
                    int t=j*16+4*u+s;
                    bool keep=((valid[j]>>(4*u+s))&1) && t>=low[i]-base && t<high[i]-base;
                    float a=keep ? z[j][i][s]*scale[i] : -INFINITY;
                    z[j][i][s]=a;
                    m=__builtin_fmaxf(m,a);
                }
            m=__builtin_fmaxf(m,arch::from_lane(m,l^16));
            m=__builtin_fmaxf(m,arch::from_lane(m,l^32));
            float alpha=top[i]==m ? 1.f : exp2_fast((top[i]-m)*1.4426950408889634f);
            top[i]=m;
            float safe=m==-INFINITY ? 0.f : m,sum=0.f;
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int s=0;s<4;++s) {
                    float a=weight(z[j][i][s],safe);
                    sum+=a;
                    prob[j][i].slot(s)=base_types::convertor<T,float>::convert(a);
                }
            sum+=arch::from_lane(sum,l^16);
            sum+=arch::from_lane(sum,l^32);
            den[i]=den[i]*alpha+sum;
#pragma unroll
            for (int s=0;s<4;++s) {
#ifdef KITTENS_GFX936
                float a=arch::from_lane(alpha,16*u+4*s+u);
#else
                float a=alpha;
#endif
#pragma unroll
                for (int d=0;d<D;++d) o[i][d].tiles[0][0].slot(s)*=a;
            }
        }
#pragma unroll
        for (int d=0;d<D;++d) {
#pragma unroll
            for (int j=0;j<J;++j) {
                auto vt=value_columns(key[j].value(d,p.fk));
#pragma unroll
                for (int i=0;i<I;++i) {
                    auto& a=o[i][d].tiles[0][0];
                    mma_ABt_base(a,vt,prob[j][i],a);
                }
            }
            if (d%2) arch::schedule_boundary();
        }
    }
#pragma unroll
    for (int i=0;i<I;++i) {
        float mul=den[i] ? unit(p.sv)/den[i] : 0.f;
        float z=den[i] ? top[i]+logf(den[i]) : -INFINITY;
#pragma unroll
        for (int d=0;d<D;++d) {
            auto out=columns(o[i][d]);
            if (i*16+r<seq.count) {
#pragma unroll
                for (int s=0;s<4;++s)
                    finish(p,seq.base+i*16+r,col(d)+s,out.tiles[0][0].slot(s)*mul,z);
            }
        }
    }
    return;
}
} // namespace hk_mla::detail
