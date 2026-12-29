// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"
#include "workspace.cuh"

namespace hk_train {
enum class order { nt, nn, tn, tt };
enum class scaling { tensor, row, block128 };
struct scales { view<float> a,b; scaling mode=scaling::tensor; };

namespace detail {
struct matrix {
    const void *a,*b;
    void* out;
    size_t da,db,dy,batches;
    int m,n,k,splits;
    bool outer_a,outer_b,fp32,fp16;
    const float *sa,*sb;
    size_t ba,bb;
    scaling mode;
    bool vectors;
    float* part;
};

using packet=unsigned __attribute__((ext_vector_type(4)));
using pair=arch::byte_pair;

// Each lane reads one continuous 16-byte packet, including in the two
// weight-gradient panels. Exchange one row/column bit per butterfly step.
// For outer K, a wave reads 64 columns from 8 or 16 adjacent rows.
template<int V,int Bit=1>
__device__ inline packet exchange(packet p,int r) {
    using unit=std::conditional_t<V==8,uint16_t,uint8_t>;
    using whole=unit __attribute__((ext_vector_type(V)));
    using part=unit __attribute__((ext_vector_type(V/2)));
    whole v=__builtin_bit_cast(whole,p);
    part s{};
    bool hi=r&Bit;
#pragma unroll
    for (int j=0;j<V/2;++j) {
        int i=j+j/Bit*Bit;
        s[j]=hi ? v[i] : v[i+Bit];
    }
    auto z=__builtin_bit_cast(pair,s);
    z[0]=__shfl_xor(z[0],(64/V)*Bit,64);
    z[1]=__shfl_xor(z[1],(64/V)*Bit,64);
    s=__builtin_bit_cast(part,z);
#pragma unroll
    for (int j=0;j<V/2;++j) {
        int i=j+j/Bit*Bit;
        v[i]=hi ? s[j] : v[i];
        v[i+Bit]=hi ? v[i+Bit] : s[j];
    }
    packet y=__builtin_bit_cast(packet,v);
    if constexpr (Bit*2<V) return exchange<V,Bit*2>(y,r);
    else return y;
}

template<class T> struct strip {
    static constexpr int V=16/sizeof(T),BK=4*V;
    using stage=st<T,64,BK>;
    // Scatter the high row bits over the eight 16-byte bank groups.
    // The mapping is a permutation within each MMAC row fragment.
    __device__ static int map_row(int r) {
        if constexpr (V==8) return r ^ ((r>>4)&1) ^ ((r>>3)&4);
        else return r ^ ((r>>2)&12);
    }
    const T* base;
    size_t x,y,rows,cols;
    bool outer;
    __device__ void init(const T* ptr,size_t start,int dim,int k,bool trans) {
        int id=threadIdx.x;
        int r=id/4,u=id%4;
        base=ptr;
        outer=trans;
        x=trans ? (id%256)/(64/V) : start+r;
        y=trans ? start+id/256*64+id%(64/V)*V : u*V;
        rows=trans ? k : dim;
        cols=trans ? dim : k;
        return;
    }
    __device__ packet fetch(size_t k) const {
        size_t i=x+(outer ? k : 0),j=y+(outer ? 0 : k);
        packet v{};
        if (i<rows && j<cols) {
            auto p=base+i*cols+j;
            if (!(uintptr_t(p)&15) && j+V<=cols)
                __builtin_memcpy(&v,__builtin_assume_aligned(p,16),16);
            else {
                using unit=std::conditional_t<V==8,uint16_t,uint8_t>;
                using bits=unit __attribute__((ext_vector_type(V)));
                bits raw{};
#pragma unroll
                for (int h=0;h<V;++h)
                    raw[h]=j+h<cols ? __builtin_bit_cast(unit,p[h]) : 0;
                v=__builtin_bit_cast(packet,raw);
            }
        }
        return v;
    }
    __device__ void commit(unsigned* sm,packet v) const {
        int id=threadIdx.x;
        int r=id/4,u=id%4;
        if (outer) {
            int i=(id%64)/(64/V);
            v=exchange<V>(v,i);
            r=id/256*64+id%(64/V)*V+i;
            u=id/64%4;
        }
        int pos=stage::index((map_row(r)*4+u)*V)*sizeof(T)/4;
        if (pos&2) v=v.zwxy;
        __builtin_memcpy(__builtin_assume_aligned(sm+(pos&~3),16),&v,16);
        return;
    }
    __device__ static pair get(unsigned* sm,int r,int k) {
        int j=map_row(r+laneid()%16)*BK+k*(BK/2)+(laneid()/16)*(BK/8);
        pair v;
        __builtin_memcpy(&v,__builtin_assume_aligned(sm+stage::index(j)*sizeof(T)/4,8),8);
        return v;
    }
};

template<class A,class B>
__device__ inline arch::f32x4 dot(pair a,pair b,arch::f32x4 x) {
    if constexpr (std::is_same_v<A,bf16>)
        return arch::mmac(std::bit_cast<arch::i16x4>(a),std::bit_cast<arch::i16x4>(b),x);
    else if constexpr (std::is_same_v<A,half>)
        return arch::mmac_f16(std::bit_cast<arch::f16x4>(a),std::bit_cast<arch::f16x4>(b),x);
#ifdef KITTENS_GFX938
    else return arch::mmac_fp8<A,B>(a,b,x);
#endif
}

__device__ inline int dr(int h) {
#ifdef KITTENS_GFX936
    (void)h;
    return laneid()%16;
#else
    return laneid()/16*4+h;
#endif
}
__device__ inline int dc(int h) {
#ifdef KITTENS_GFX936
    return 4*h+laneid()/16;
#else
    (void)h;
    return laneid()%16;
#endif
}
__device__ inline void result(matrix p,size_t i,float x) {
    if (p.fp32) static_cast<float*>(p.out)[i]=x;
    else if (p.fp16) static_cast<half*>(p.out)[i]=cast<half>(x);
    else static_cast<bf16*>(p.out)[i]=cast<bf16>(x);
    return;
}

template<class A,class B>
__global__ __launch_bounds__(256,2) void tiled(matrix p,size_t tasks) {
    alignas(16) __shared__ unsigned sm[2048];
    constexpr int step=strip<A>::BK;
    int mi=threadIdx.x/128*32,ni=threadIdx.x/64%2*32;
    unsigned mc=(p.m+63u)/64,nc=(p.n+63u)/64,ng=(p.k+127u)/128;
    size_t t=blockIdx.x+size_t(gridDim.x)*(blockIdx.y+size_t(gridDim.y)*blockIdx.z);
    if (t<tasks) {
        size_t batch=t/(size_t(mc)*nc*p.splits);
        unsigned row=t/nc%mc*64,col=t%nc*64,part=t/(size_t(mc)*nc)%p.splits;
        asm volatile("" : "+v"(row), "+v"(col));
        unsigned first=ng*part/p.splits*128,end=min(unsigned(p.k),ng*(part+1)/p.splits*128);
        if constexpr (sizeof(A)==1) asm volatile("" : "+v"(batch));
        strip<A> a;
        strip<B> b;
        a.init(static_cast<const A*>(p.a)+batch*p.da,row,p.m,p.k,p.outer_a);
        b.init(static_cast<const B*>(p.b)+batch*p.db,col,p.n,p.k,p.outer_b);
        arch::f32x4 sums[2][2]{},acc[2][2]{};
        packet av=a.fetch(first),bv=b.fetch(first);
        for (unsigned k=first;k<end;k+=step) {
            __syncthreads();
            a.commit(sm,av);
            b.commit(sm+1024,bv);
            if (k+step<end) {
                av=a.fetch(k+step);
                bv=b.fetch(k+step);
            }
            __syncthreads();
#pragma unroll
            for (int s=0;s<2;++s) {
                pair l[2],r[2];
#pragma unroll
                for (int j=0;j<2;++j) {
                    l[j]=a.get(sm,mi+16*j,s);
                    r[j]=b.get(sm+1024,ni+16*j,s);
                }
#pragma unroll
                for (int i=0;i<2;++i)
#pragma unroll
                    for (int j=0;j<2;++j)
                        acc[i][j]=dot<A,B>(l[i],r[j],acc[i][j]);
            }
            if constexpr (sizeof(A)==1) {
                if (p.mode==scaling::block128 && ((k+step)%128==0 || k+step>=end)) {
#pragma unroll
                    for (int i=0;i<2;++i)
#pragma unroll
                        for (int j=0;j<2;++j)
#pragma unroll
                            for (int v=0;v<4;++v) {
                                auto y=min(row+mi+16*i+dr(v),unsigned(p.m-1));
                                auto x=min(col+ni+16*j+dc(v),unsigned(p.n-1));
                                float sa=p.sa[batch*p.ba+size_t(y)*ng+k/128];
                                float sb=p.sb[batch*p.bb+size_t(p.vectors ? x : x/128)*ng+k/128];
                                sums[i][j][v]=__builtin_fmaf(acc[i][j][v],sa*sb,sums[i][j][v]);
                                acc[i][j][v]=0;
                            }
                }
            }
        }
#pragma unroll
        for (int i=0;i<2;++i)
#pragma unroll
            for (int j=0;j<2;++j)
#pragma unroll
                for (int v=0;v<4;++v) {
                    size_t r=row+mi+16*i+dr(v),c=col+ni+16*j+dc(v);
                    if (r>=size_t(p.m) || c>=size_t(p.n)) continue;
                    float z=acc[i][j][v];
                    if constexpr (sizeof(A)==1) {
                        if (p.mode==scaling::block128) z=sums[i][j][v];
                        else z=z*p.sa[batch*p.ba+(p.mode==scaling::row ? r : 0)]*
                                 p.sb[batch*p.bb+(p.mode==scaling::row ? c : 0)];
                    }
                    if (p.part) p.part[((part*p.batches+batch)*p.m+r)*p.n+c]=z;
                    else result(p,batch*p.dy+r*p.n+c,z);
                }
    }
    return;
}

// Eight waves share an aligned 128 by 128 tile. Prefetch the next pair
// of global packets before consuming the current LDS stage.
template<narrow T>
__global__ __launch_bounds__(512,1) void full_tiles(matrix p) {
    constexpr int Side=128,H=4,LD=Side*16;
    alignas(16) __shared__ unsigned sm[2*LD];
    int wm=threadIdx.x/256,wn=threadIdx.x/64%4;
    size_t row=blockIdx.y*Side,col=blockIdx.x*Side,batch=blockIdx.z;
    strip<T> a,b;
    a.init(static_cast<const T*>(p.a)+batch*p.da,row,p.m,p.k,p.outer_a);
    b.init(static_cast<const T*>(p.b)+batch*p.db,col,p.n,p.k,p.outer_b);
    auto left=static_cast<const T*>(a.base)+a.x*a.cols+a.y;
    auto right=static_cast<const T*>(b.base)+b.x*b.cols+b.y;
    size_t dl=32*(p.outer_a ? a.cols : 1);
    size_t db=32*(p.outer_b ? b.cols : 1);
    auto next=[](const T* ptr) {
        packet v;
        __builtin_memcpy(&v,__builtin_assume_aligned(ptr,16),16);
        return v;
    };
    packet av=next(left),bv=next(right);
    arch::f32x4 acc[H][2]{};
    for (unsigned k=0;k<unsigned(p.k);k+=32) {
        __syncthreads();
        a.commit(sm,av);
        b.commit(sm+LD,bv);
        if (k+32<unsigned(p.k)) {
            left+=dl;
            right+=db;
            av=next(left);
            bv=next(right);
        }
        __syncthreads();
#pragma unroll
        for (int s=0;s<2;++s) {
            pair l[H],r[2];
#pragma unroll
            for (int i=0;i<H;++i) l[i]=a.get(sm,wm*H*16+16*i,s);
#pragma unroll
            for (int i=0;i<2;++i) r[i]=b.get(sm+LD,wn*32+i*16,s);
#pragma unroll
            for (int i=0;i<H;++i)
#pragma unroll
                for (int j=0;j<2;++j)
                    acc[i][j]=dot<T,T>(l[i],r[j],acc[i][j]);
        }
    }
#pragma unroll
    for (int i=0;i<H;++i)
#pragma unroll
        for (int j=0;j<2;++j)
#pragma unroll
            for (int h=0;h<4;++h) {
                size_t r=row+wm*H*16+i*16+dr(h),c=col+wn*32+j*16+dc(h);
                result(p,batch*p.dy+r*p.n+c,acc[i][j][h]);
            }
    return;
}

template<int=0> __global__ void join(matrix p,size_t rows) {
    size_t plane=size_t(p.m)*p.n;
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<rows;i+=gridDim.x*256) {
        float v=0;
        for (int j=0;j<p.splits;++j) v+=p.part[rows*j+i];
        result(p,i/plane*p.dy+i%plane,v);
    }
    return;
}

template<class A,class B,class D>
inline void product(view<A> av,view<B> bv,view<D> dv,order op,scales s,launch_context ctx) {
    auto a=av.get(),b=bv.get(),d=dv.get(),sa=s.a.get(),sb=s.b.get();
    require((a.rank==2 || a.rank==3) && b.rank==a.rank && d.rank==a.rank,"expected matrices or batches");
    require(op==order::nn || op==order::nt || op==order::tn || op==order::tt,"bad transpose mode");
    int i=a.rank-2,count=i ? a.d[0] : 1;
    bool ta=op==order::tn || op==order::tt,nb=op==order::nn || op==order::tn;
    int m=a.d[i+ta],k=a.d[i+!ta],n=b.d[i+nb];
    require(b.d[i+!nb]==k && d.d[i]==m && d.d[i+1]==n,"incompatible matrix dimensions");
    if (i) require(b.d[0]==count && d.d[0]==count && (count==1 || d.stride),"overlapping or unequal batches");
    else dense({a,b,d});
    matrix p{};
    p.a=a.ptr; p.b=b.ptr; p.out=d.ptr;
    p.da=a.stride; p.db=b.stride; p.dy=d.stride;
    p.batches=count; p.m=m; p.n=n; p.k=k;
    p.outer_a=ta; p.outer_b=nb;
    p.fp32=std::is_same_v<D,float>; p.fp16=std::is_same_v<D,half>;
    if constexpr (sizeof(A)==1) {
        dense({sa,sb});
        p.sa=sa.as<float>(); p.sb=sb.as<float>();
        p.mode=s.mode;
        if (s.mode==scaling::tensor) require(sa.matches({1}) && sb.matches({1}),"T scales must be [1]");
        else if (s.mode==scaling::row) {
            require((sa.matches({m}) || sa.matches({count,m})) &&
                    (sb.matches({n}) || sb.matches({count,n})),"bad R scales");
            p.ba=sa.rank==2 ? m : 0;
            p.bb=sb.rank==2 ? n : 0;
        } else {
            int g=(k-1)/128+1,h=(n-1)/128+1;
            require(s.mode==scaling::block128 && (sa.matches({m,g}) || sa.matches({count,m,g})) &&
                (sb.matches({h,g}) || sb.matches({count,h,g}) || sb.matches({n,g}) ||
                 sb.matches({count,n,g})),"bad B128 scales");
            p.vectors=sb.d[sb.rank-2]==n;
            p.ba=sa.rank==3 ? sa.stride : 0;
            p.bb=sb.rank==3 ? sb.stride : 0;
        }
    }
    ctx.validate({a,b,sa,sb},{d});
    int dev;
    HK_CHECK(hipGetDevice(&dev));
    size_t tasks=size_t(count)*((m+63u)/64)*((n+63u)/64);
    size_t volume=size_t(count)*m*n;
    if constexpr (sizeof(A)==2) {
        // Keep small grids eligible for a deterministic split. A broadcast
        // batch has zero stride and keeps its initial packet alignment.
        if (!(m%128 || n%128 || k%32) && tasks/4>=size_t(units(dev)) &&
            m/128<=65535 && n/128<=65535 && count<=65535 &&
            !((uintptr_t(a.ptr)|uintptr_t(b.ptr))&15) &&
            (count==1 || !((a.stride|b.stride)&7))) {
            full_tiles<A><<<dim3(n/128,m/128,count),512,0,ctx.stream>>>(p);
            HK_CHECK(hipGetLastError());
            return;
        }
    }
    p.splits=1;
    if (k>=1024 && tasks<size_t(units(dev)) && volume<=slot_bytes/8) {
        hipStreamCaptureStatus state;
        HK_CHECK(hipStreamIsCapturing(ctx.stream,&state));
        if (state==hipStreamCaptureStatusNone)
            p.splits=int(std::min({(size_t(units(dev))*2+tasks-1)/tasks,size_t(k/512),
                                   slot_bytes/4/volume,size_t(32)}));
    }
    split_lease lease(ctx.stream,p.splits>1 ? volume*p.splits*4 : slot_bytes+1);
    p.part=lease.data();
    if (!p.part) p.splits=1;
    tasks*=p.splits;
    unsigned gx=grid(tasks);
    size_t outer=(tasks-1)/gx+1;
    unsigned gy=grid(outer);
    size_t gz=(outer-1)/gy+1;
    require(gz<=65535,"grid exceeds device limits");
    tiled<A,B><<<dim3(gx,gy,unsigned(gz)),256,0,ctx.stream>>>(p,tasks);
    HK_CHECK(hipGetLastError());
    if (p.part) {
        join<><<<grid((volume+255)/256),256,0,ctx.stream>>>(p,volume);
        HK_CHECK(hipGetLastError());
        lease.release();
    }
    return;
}
} // namespace detail

template<detail::narrow T,class D> requires (std::is_same_v<T,D> || std::is_same_v<D,float>)
inline void gemm(view<T> a,view<T> b,view<D> out,order op=order::nt,hipStream_t st=nullptr) {
    detail::product(a,b,out,op,{}, {st});
    return;
}
} // namespace hk_train
