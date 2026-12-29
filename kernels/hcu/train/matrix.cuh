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
    bool fp32,fp16;
    const float *sa,*sb;
    size_t ba,bb;
    scaling mode;
    bool vectors;
    float* part;
};

using packet=unsigned __attribute__((ext_vector_type(4)));
using pair=arch::byte_pair;

// Each outer-K wave reads 64 adjacent columns per row. Split these
// into two 32-column panels and flip bank bit 4 for the second panel.
// The matrix read reverses that XOR and returns two columns 16 apart.
template<class T,bool Outer,int Side,int Threads,bool Aligned>
struct panel {
    static constexpr int V=16/sizeof(T),Q=64/V,Count=Side*Q/Threads;
    static constexpr int Depth=32/sizeof(T);
    static_assert(Count>0 && Side*Q%Threads==0);
    packet data[Count];
    const T* base;
    unsigned origin,dim,k;
    __device__ void fetch(unsigned step) {
#pragma unroll
        for (int i=0;i<Count;++i) {
            int id=threadIdx.x+Threads*i;
            unsigned r=id/Q%64,u=id%Q*V,band=id/Q/64*64;
            unsigned y=Outer ? step+r : origin+band+r;
            unsigned x=Outer ? origin+band+u : step+u;
            unsigned width=Outer ? dim : k;
            unsigned height=Outer ? k : dim;
            if constexpr (Aligned) {
                // Padding rows may reuse the final input row. They are
                // never allowed to contribute to a live output.
                if constexpr (!Outer) y=min(y,height-1);
                if constexpr (Outer) x=min(x,width-V);
                auto ptr=base+size_t(y)*width+x;
                __builtin_memcpy(&data[i],__builtin_assume_aligned(ptr,16),16);
            } else {
                packet v{};
                if (y<height && x<width) {
                    auto ptr=base+size_t(y)*width+x;
                    if (!(uintptr_t(ptr)&15) && x+V<=width)
                        __builtin_memcpy(&v,__builtin_assume_aligned(ptr,16),16);
                    else if (x+V<=width)
                        __builtin_memcpy(&v,ptr,16);
                    else {
                        using unit=std::conditional_t<V==8,uint16_t,uint8_t>;
                        constexpr int D=V/4;
#pragma unroll
                        for (int l=0;l<4;++l) {
                            unsigned word=0;
#pragma unroll 1
                            for (int j=0;j<D;++j) {
                                int u=l*D+j;
                                if (x+u<width)
                                    word|=unsigned(__builtin_bit_cast(unit,ptr[u]))<<(j*32/D);
                            }
                            v[l]=word;
                        }
                    }
                }
                data[i]=v;
            }
        }
        return;
    }
    __device__ void commit(unsigned* sm) const {
#pragma unroll
        for (int i=0;i<Count;++i) {
            int id=threadIdx.x+i*Threads,pos;
            auto v=data[i];
            if constexpr (Outer) {
                int h=id/(Q/2)%2;
                int lane=(id/Q)%Depth*(Q/2)+id%(Q/2);
                // A panel occupies 64 packets for 16 or 32 rows.
                pos=(id/128*2+h)*64+(lane^(h*4));
            } else {
                // Interleave the eight-byte groups across the bank set.
                int row=id/Q;
                int x=(id*2)^((row/(2/sizeof(T)))%(Q*2));
                if (x&1) v=v.zwxy;
                pos=x/2;
            }
            __builtin_memcpy(__builtin_assume_aligned(sm+4*pos,16),&v,16);
        }
        return;
    }
    template<int H>
    __device__ static void read(const unsigned* sm,int offset,int step,pair (&frag)[H]) {
        if constexpr (Outer) {
            packet temp[H/2];
#pragma unroll
            for (int i=0;i<H/2;++i) {
                int col=offset+i*32;
                int h=col/32%2;
                int pos=((col/64*Q/2+step)*2+h)*64+(laneid()^(h*4));
                unsigned addr=unsigned(reinterpret_cast<uintptr_t>(sm+4*pos));
                if constexpr (sizeof(T)==2)
                    asm volatile("ds_read_m32x16_b16 %0,%1" : "=v"(temp[i]) : "v"(addr) : "memory");
#ifdef KITTENS_GFX938
                else
                    asm volatile("ds_read_m32x32_b8 %0,%1" : "=v"(temp[i]) : "v"(addr) : "memory");
#endif
            }
#pragma unroll
            for (int i=0;i<H/2;++i) {
                asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(temp[i]) :: "memory");
                __builtin_memcpy(&frag[2*i],&temp[i],16);
            }
        } else {
#pragma unroll
            for (int i=0;i<H;++i) {
                int r=offset+16*i+laneid()%16;
                int pos=r*2*Q+((step*4+laneid()/16)^((r/(2/sizeof(T)))%(2*Q)));
                __builtin_memcpy(&frag[i],__builtin_assume_aligned(sm+pos*2,8),8);
            }
        }
        return;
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

// Reuse the panels as private 16 x 32 wave bands. On the native layout
// each lane contributes one of four interleaved columns. On col_l the
// four rows are consecutive, with adjacent lanes owning adjacent columns.
#ifdef KITTENS_GFX936
constexpr bool native=true;
#else
constexpr bool native=false;
#endif
__device__ inline unsigned encode(float a,float b,bool fp16) {
    asm volatile("" : "+v"(a), "+v"(b));
    if (fp16) return arch::fp16_pair_bits(a,b);
#ifdef KITTENS_GFX936
    return unsigned(arch::bf16_bits(a))|(unsigned(arch::bf16_bits(b))<<16);
#else
    return arch::bf16_pair_bits(a,b);
#endif
}
__device__ inline int word(int r,int c) {
    return 16*r+(c^(((r>>2)&1)*8));
}

template<int I,int J>
__device__ inline void write(matrix p,unsigned* sm,size_t batch,int part,unsigned row,unsigned col,
                             const arch::f32x4 (&acc)[I][J]) {
    unsigned* mem=sm+warpid()*512;
    int id=laneid(),r=id%16,q=id/16;
    bool wide=p.part || p.fp32;
    auto dst=p.part ? static_cast<void*>(p.part) : p.out;
    size_t start=p.part ? (part*p.batches+batch)*p.m*p.n : batch*p.dy;
    int width=wide ? 4 : 8;
    if (p.n%width || ((uintptr_t(dst)+start*(wide ? 4 : 2))&15)) {
#pragma unroll
        for (int i=0;i<I;++i)
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int s=0;s<4;++s) {
                    unsigned y=row+16*i+dr(s),x=col+16*j+dc(s);
                    if (y>=unsigned(p.m) || x>=unsigned(p.n)) continue;
                    size_t off=start+size_t(y)*p.n+x;
                    if (p.part) p.part[off]=acc[i][j][s];
                    else result(p,off,acc[i][j][s]);
                }
        return;
    }
#pragma unroll
    for (int i=0;i<I;++i)
#pragma unroll
        for (int j=0;j<J;j+=2) {
            if (wide) {
#pragma unroll
                for (int k=0;k<2;++k)
#pragma unroll
                    for (int s=0;s<4;++s)
                        mem[256*k+64*s+16*(native ? q^s : q)+r]=__float_as_uint(acc[i][j+k][s]);
                arch::wait_lds();
#pragma unroll
                for (int k=0;k<2;++k) {
                    packet v;
                    if constexpr (native) {
#pragma unroll
                        for (int l=0;l<4;++l) v[l]=mem[256*k+64*q+16*(l^q)+r];
                    } else __builtin_memcpy(&v,__builtin_assume_aligned(mem+256*k+id*4,16),16);
                    unsigned y=row+16*i+(native ? r : 4*(r/4)+q);
                    unsigned x=col+16*(j+k)+(native ? 4*q : 4*(r%4));
                    if (y<unsigned(p.m) && x<unsigned(p.n)) {
                        auto ptr=static_cast<float*>(dst)+start+size_t(y)*p.n+x;
                        __builtin_memcpy(__builtin_assume_aligned(ptr,16),&v,16);
                    }
                }
            } else {
#pragma unroll
                for (int k=0;k<2;++k)
#pragma unroll
                    for (int l=0;l<2;++l) {
                        auto v=acc[i][j+k];
                        unsigned u=encode(v[2*l],v[2*l+1],p.fp16);
                        if constexpr (native) mem[128*k+64*l+16*(q^l)+r]=u;
                        else {
                            unsigned t=arch::swap_neighbor_lanes(u);
                            unsigned w=(r&1) ? ((u&0xffff0000u)|(t>>16)) : ((u&65535u)|(t<<16));
                            mem[word(4*q+2*l+(r&1),8*k+r/2)]=w;
                        }
                    }
                arch::wait_lds();
                packet v;
                unsigned y,x;
                if constexpr (native) {
                    int k=q/2,l=q%2;
                    unsigned u[4];
#pragma unroll
                    for (int h=0;h<4;++h) u[h]=mem[128*k+64*l+16*(h^l)+r];
#pragma unroll
                    for (int h=0;h<2;++h) {
                        v[h]=(u[2*h]&65535u)|(u[2*h+1]<<16);
                        v[h+2]=(u[2*h]>>16)|(u[2*h+1]&0xffff0000u);
                    }
                    y=row+16*i+r;
                    x=col+16*(j+k)+8*l;
                } else {
                    __builtin_memcpy(&v,__builtin_assume_aligned(mem+word(id/4,id%4*4),16),16);
                    y=row+16*i+id/4;
                    x=col+16*j+id%4*8;
                }
                if (y<unsigned(p.m) && x<unsigned(p.n)) {
                    auto ptr=static_cast<unsigned char*>(dst)+(start+size_t(y)*p.n+x)*2;
                    __builtin_memcpy(__builtin_assume_aligned(ptr,16),&v,16);
                }
            }
            if (i+1<I || j+2<J) arch::wait_lds();
        }
    return;
}

// One packet per lane per KiB, with the next K panel in registers
// while the current LDS panel feeds the two or four MMAC depth steps.
template<class A,class B,bool OuterA,bool OuterB,int M,int N,bool Aligned,
         int WM=(M>=128 ? 64 : 32),int WN=(M>=256 ? 64 : 32),int Threads=(M/WM)*(N/WN)*64>
__global__ __launch_bounds__(Threads,1) void tiles(matrix p,size_t tasks) {
    constexpr int I=WM/16,J=WN/16,Q=sizeof(A)*4;
    constexpr bool Byte=sizeof(A)==1;
    static_assert((M+N)*Q*4>=Threads/64*512);
    alignas(16) __shared__ unsigned sm[(M+N)*Q*4];
    __shared__ float scale[Byte ? M+N : 1];
    size_t task=blockIdx.x+size_t(gridDim.x)*(blockIdx.y+size_t(gridDim.y)*blockIdx.z);
    if (task>=tasks) return;
    unsigned mc=(p.m+M-1u)/M,nc=(p.n+N-1u)/N,ng=(p.k+127u)/128;
    size_t batch=0;
    unsigned part=0,block=unsigned(task);
    if (p.batches>1 || p.splits>1 || task>UINT_MAX) {
        size_t plane=size_t(mc)*nc;
        batch=task/plane/p.splits;
        part=task/plane%p.splits;
        block=unsigned(task%plane);
    }
    unsigned row=block/nc*M,col=block%nc*N;
    if (size_t(mc)*nc>UINT_MAX) {
        row=task/nc%mc*M;
        col=task%nc*N;
    }
    // Avoid hoisting uniform scale and store offsets across a long
    // masked loop. These values are lane-local until the epilogue.
    if constexpr (!Aligned) {
        asm volatile("" : "+v"(row), "+v"(col));
        if constexpr (Byte)
            asm volatile("" : "+v"(batch), "+v"(p.da), "+v"(p.db),
                              "+v"(p.ba), "+v"(p.bb), "+v"(p.dy));
    }
    unsigned first=ng*part/p.splits*128,end=min(unsigned(p.k),ng*(part+1)/p.splits*128);
    int mi=warpid()/(N/WN)*WM,ni=warpid()%(N/WN)*WN;
    panel<A,OuterA,M,Threads,Aligned> a{{},static_cast<const A*>(p.a)+batch*p.da,row,unsigned(p.m),unsigned(p.k)};
    panel<B,OuterB,N,Threads,Aligned> b{{},static_cast<const B*>(p.b)+batch*p.db,col,unsigned(p.n),unsigned(p.k)};
    unsigned* right=sm+M*Q*4;
    arch::f32x4 sums[I][J]{},acc[I][J]{};
    a.fetch(first);
    b.fetch(first);
    for (unsigned k=first;k<end;k+=64) {
        __syncthreads();
        a.commit(sm);
        b.commit(right);
        if constexpr (Byte) {
            bool grouped=p.mode==scaling::block128;
            if (grouped ? k%128==0 : k==first) {
                int t=threadIdx.x;
                size_t stride=grouped ? ng : 1,g=grouped ? k/128 : 0;
                if (t<M) {
                    unsigned r=min(row+t,unsigned(p.m-1));
                    scale[t]=p.sa[batch*p.ba+(p.mode==scaling::tensor ? 0 : r*stride)+g];
                }
                if (t<N) {
                    unsigned c=min(col+t,unsigned(p.n-1));
                    if (grouped && !p.vectors) c/=128;
                    scale[M+t]=p.sb[batch*p.bb+(p.mode==scaling::tensor ? 0 : c*stride)+g];
                }
            }
        }
        if (k+64<end) {
            a.fetch(k+64);
            b.fetch(k+64);
        }
        __syncthreads();
#pragma unroll
        for (int step=0;step<Q/2;++step) {
            pair l[I],r[J];
            a.read(sm,mi,step,l);
            b.read(right,ni,step,r);
#pragma unroll
            for (int i=0;i<I;++i)
#pragma unroll
                for (int j=0;j<J;++j)
                    acc[i][j]=dot<A,B>(l[i],r[j],acc[i][j]);
        }
        if constexpr (Byte) {
            if (p.mode==scaling::block128 && ((k+64)%128==0 || k+64>=end)) {
#pragma unroll
                for (int i=0;i<I;++i)
#pragma unroll
                    for (int j=0;j<J;++j)
#pragma unroll
                        for (int v=0;v<4;++v) {
                            float g=scale[mi+16*i+dr(v)]*scale[M+ni+16*j+dc(v)];
                            sums[i][j][v]=__builtin_fmaf(acc[i][j][v],g,sums[i][j][v]);
                            acc[i][j][v]=0;
                        }
            }
        }
    }
    if constexpr (Byte) {
#pragma unroll
        for (int i=0;i<I;++i)
#pragma unroll
            for (int j=0;j<J;++j)
#pragma unroll
                for (int v=0;v<4;++v) {
                    float x=acc[i][j][v];
                    acc[i][j][v]=p.mode==scaling::block128 ? sums[i][j][v] :
                        x*scale[mi+16*i+dr(v)]*scale[M+ni+16*j+dc(v)];
                }
    }
    __syncthreads();
    write(p,sm,batch,part,row+mi,col+ni,acc);
    return;
}

template<int V> __global__ void join(matrix p,size_t rows) {
    size_t plane=size_t(p.m)*p.n;
    for (size_t i=(size_t(blockIdx.x)*256+threadIdx.x)*V;i<rows;i+=gridDim.x*256*V) {
        vec<float,V> v{};
        for (int j=0;j<p.splits;++j) {
            auto w=load<float,V>(p.part+rows*j+i);
#pragma unroll
            for (int k=0;k<V;++k) v.v[k]+=w.v[k];
        }
        size_t out=p.batches==1 ? i : i/plane*p.dy+i%plane;
        auto dst=static_cast<unsigned char*>(p.out);
        if (p.fp32) store(reinterpret_cast<float*>(dst)+out,v);
        else {
            vec<unsigned short,V> w;
#pragma unroll
            for (int k=0;k<V;++k)
                w.v[k]=p.fp16 ? __builtin_bit_cast(unsigned short,cast<half>(v.v[k])) :
                                 __builtin_bit_cast(unsigned short,cast<bf16>(v.v[k]));
            store(reinterpret_cast<unsigned short*>(dst)+out,w);
        }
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
    size_t volume=size_t(count)*m*n;
    unsigned cu=units(dev);
    constexpr unsigned V=16/sizeof(A);
    bool aligned=!(k%64 || (ta && m%V) || (nb && n%V)) &&
        !((uintptr_t(a.ptr)|uintptr_t(b.ptr))&15) && (count==1 || !((a.stride|b.stride)%V));
    auto submit=[&]<int M,int N,bool Aligned>() {
        size_t tasks=size_t(count)*((m+M-1u)/M)*((n+N-1u)/N);
        p.splits=1;
        if (k>=1024 && tasks<cu && volume<=slot_bytes/8) {
            hipStreamCaptureStatus state;
            HK_CHECK(hipStreamIsCapturing(ctx.stream,&state));
            if (state==hipStreamCaptureStatusNone)
                p.splits=int(std::min({(size_t(cu)*2+tasks-1)/tasks,size_t(k/512),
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
        auto run=[&]<bool OA,bool OB>() {
            constexpr int Threads=(M>=256 || (M==128 && N==128)) ? 512 : 256;
            tiles<A,B,OA,OB,M,N,Aligned><<<dim3(gx,gy,unsigned(gz)),Threads,0,ctx.stream>>>(p,tasks);
            return;
        };
        if (ta) {
            if (nb) run.template operator()<true,true>();
            else run.template operator()<true,false>();
        } else {
            if (nb) run.template operator()<false,true>();
            else run.template operator()<false,false>();
        }
        HK_CHECK(hipGetLastError());
        if (p.part) {
            bool pack=n%4==0 && !(uintptr_t(p.out)&(4*sizeof(D)-1)) && (count==1 || !(p.dy%4));
            if (pack) join<4><<<grid((volume+1023)/1024),256,0,ctx.stream>>>(p,volume);
            else join<1><<<grid((volume+255)/256),256,0,ctx.stream>>>(p,volume);
            HK_CHECK(hipGetLastError());
            lease.release();
        }
        return;
    };
    size_t large=size_t(count)*((m+127u)/128)*((n+127u)/128);
    if (!aligned) submit.template operator()<64,64,false>();
    else if (m>=96 && n>=96 && large>=cu) submit.template operator()<128,128,true>();
    else if constexpr (sizeof(A)==2) {
        if (m>=96 && n>=64 &&
#ifdef KITTENS_GFX938
            2*large>=cu*3/4
#else
            2*large>=cu && k>=256
#endif
        ) submit.template operator()<128,64,true>();
        else submit.template operator()<64,64,true>();
    } else submit.template operator()<64,64,true>();
    return;
}
} // namespace detail

template<detail::narrow T,class D> requires (std::is_same_v<T,D> || std::is_same_v<D,float>)
inline void gemm(view<T> a,view<T> b,view<D> out,order op=order::nt,hipStream_t st=nullptr) {
    detail::product(a,b,out,op,{}, {st});
    return;
}
} // namespace hk_train
