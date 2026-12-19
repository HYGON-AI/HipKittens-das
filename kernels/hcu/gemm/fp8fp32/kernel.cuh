// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#ifndef KITTENS_GFX938
#error "Scaled FP8 GEMM requires KITTENS_GFX938"
#else

#include "../shared/block.cuh"
#include "../shared/workspace.cuh"
#include <algorithm>
#include <string_view>

namespace hk_fp8 {
using namespace kittens;
template<class T> using matrix = gl<T,-1,-1,-1,-1>;

namespace detail {
inline hk_gemm::detail::Slot split_pool[16][4];
using Lease = hk_gemm::detail::PoolLease<split_pool>;
template<class T> using panel = st<T,64,64>;
using packet = unsigned __attribute__((ext_vector_type(4)));

// Four threads cover a row. Even a shifted FP8 base is naturally aligned
// for this byte copy. Only a partial last packet needs individual bounds.
template<fp8_value T, int Rows, int Threads, bool Tail>
struct transfer {
    static constexpr int count = Rows*4/Threads;
    packet data[count];

    __device__ void fetch(matrix<T> x, int row, int k) {
#pragma unroll
        for (int i=0; i<count; ++i) {
            const int t = i*Threads+threadIdx.x;
            const int u = row+t/4, col = k+16*(t%4);
            if constexpr (Tail) {
                if (u>=x.rows() || col>x.cols()-16) {
                    packet v{};
#pragma unroll
                    for (int j=0; j<16; ++j)
                        if (u<x.rows() && col+j<x.cols())
                            v[j/4] |= unsigned(x[{u,col+j}].bits)<<(8*(j%4));
                    data[i]=v;
                    continue;
                }
            }
            __builtin_memcpy(&data[i],&x[{u,col}],16);
        }
        return;
    }

    __device__ void commit(panel<T>* dst) const {
#pragma unroll
        for (int i=0; i<count; ++i) {
            const int j = (i*Threads+threadIdx.x)*16;
            const int pos = panel<T>::index(j%4096);
            // The panel XOR can exchange the two 8-byte halves.
            packet v = (pos&8) ? data[i].zwxy : data[i];
            __builtin_memcpy(__builtin_assume_aligned(dst[j/4096].data+(pos&~15),16),&v,16);
        }
        return;
    }
};

template<int R, class T>
__device__ inline void read(rt<T,R,32>& dst, const panel<T>* panels, int row, int k) {
#pragma unroll
    for (int i=0; i<R/16; ++i) {
        const int u = row+16*i+laneid()%16;
        const int j = panel<T>::index((u%64)*64+k+8*(laneid()/16));
        __builtin_memcpy(dst.tiles[i][0].data,
                         __builtin_assume_aligned(panels[u/64].data+j,8),8);
    }
    return;
}

template<class D>
__device__ inline D narrow(float x) {
    // Finish the second FP32 multiply before conversion, including on
    // the scalar path where DTK could otherwise select fma_mixlo_f16.
    if constexpr (std::is_same_v<D,half>) asm("" : "+v"(x));
    return base_types::convertor<D,float>::convert(x);
}

struct scales {
    const float *a, *b;
    bool rowwise;
    __device__ float left(int u) const { return a[rowwise ? u : 0]; }
    __device__ float right(int v) const { return b[rowwise ? v : 0]; }
};

template<int M, int N, int BK, bool Vector=false, bool Tail=false, bool Split=false,
         fp8_value A, fp8_value B, class D, int Threads=(M==64 ? 256 : 512)>
__global__ __launch_bounds__(Threads,2)
void scaled(matrix<A> a, matrix<B> bt, matrix<D> out, scales scale,
            arch::f32x4* partial, int splits) {
    constexpr int R=M==256 ? 64 : 32, C=N/2, panels=BK/64;
    static_assert(!Vector || (M>=128 && !Tail && sizeof(D)==2));
    static_assert(!Split || (M==64 && N==64 && BK==128 && !Tail));
    __shared__ panel<A> as[panels][M/64];
    __shared__ panel<B> bs[panels][N/64];
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    const int tm=1+(m-1)/M, tn=1+(n-1)/N;
    int t=blockIdx.x, start=0, end=k;
    if constexpr (Split) {
        const int u=t/(tm*tn);
        t%=tm*tn;
        start=int((int64_t(k/BK)*u/splits)*BK);
        end=int((int64_t(k/BK)*(u+1)/splits)*BK);
    }
    int x=t/tn, y=t%tn;
    if constexpr (M>64) {
        if (tm%4==0) {
            x=t/(4*tn)*4+t%4;
            y=t/4%tn;
        }
    }
    // Keep the wave offset in VALU for the 64x64 accumulator. Broadcasting
    // it to an SGPR extends LDS address lifetimes across the K loop.
    const int warp=M==256 ? warpid() : __builtin_amdgcn_readfirstlane(warpid());
    const int mi=warp/2*R, ni=warp%2*C;
    const int row=x*M+mi, col=y*N+ni;
    rt_fl<R,C,col_l> acc{};
    transfer<A,M,Threads,Tail> next_a[panels];
    transfer<B,N,Threads,Tail> next_b[panels];
    auto prefetch=[&](int j) {
#pragma unroll
        for (int p=0; p<panels; ++p) {
            next_a[p].fetch(a,x*M,j+64*p);
            next_b[p].fetch(bt,y*N,j+64*p);
        }
        return;
    };
    auto commit=[&]() {
#pragma unroll
        for (int p=0; p<panels; ++p) {
            next_a[p].commit(as[p]);
            next_b[p].commit(bs[p]);
        }
        return;
    };
    auto consume=[&]() {
#pragma unroll
        for (int j=0; j<BK; j+=32) {
            rt<A,R,32> av;
            rt<B,C,32> bv;
            read(av,as[j/64],mi,j%64);
            read(bv,bs[j/64],ni,j%64);
            mma_ABt(acc,av,bv,acc);
        }
        return;
    };

    prefetch(start);
    commit();
    __syncthreads();
    const int steps=1+(end-start-1)/BK;
#pragma unroll 1
    for (int step=1; step<steps; ++step) {
        prefetch(start+step*BK);
        arch::schedule_boundary();
        consume();
        arch::schedule_boundary();
        __syncthreads();
        commit();
        __syncthreads();
    }
    consume();
    if constexpr (Split) {
#pragma unroll
        for (int i=0; i<4; ++i)
            partial[(blockIdx.x*4+i)*256+threadIdx.x] =
                std::bit_cast<arch::f32x4>(acc.tiles[i/2][i%2].data);
        return;
    }

    // Each lane owns four rows per fragment, one column per fragment.
    float sa[R/4], sb[C/16];
#pragma unroll
    for (int i=0; i<R/4; ++i) {
        const int u=row+16*(i/4)+4*(laneid()/16)+i%4;
        sa[i]=(!Tail || u<m) ? scale.left(u) : 0.f;
    }
#pragma unroll
    for (int j=0; j<C/16; ++j) {
        const int v=col+16*j+laneid()%16;
        sb[j]=(!Tail || v<n) ? scale.right(v) : 0.f;
    }
#pragma unroll
    for (int i=0; i<R/16; ++i)
#pragma unroll
        for (int j=0; j<C/16; ++j)
#pragma unroll
            for (int s=0; s<4; ++s) {
                auto& slot=acc.tiles[i][j].slot(s);
                const float value=(slot*sa[4*i+s])*sb[j];
                if constexpr (Vector) slot=value;
                else {
                    const int u=row+16*i+4*(laneid()/16)+s, v=col+16*j+laneid()%16;
                    if (!Tail || (u<m && v<n)) out[{u,v}]=narrow<D>(value);
                }
            }
    if constexpr (Vector) hk_gemm::detail::lds_pk(out,acc,{row/R,col/C},as);
    return;
}

template<class D>
__global__ void reduce(matrix<D> out, scales scale, const arch::f32x4* partial, int splits) {
    const int t=blockIdx.x, tn=out.cols()/64;
    const int row=64*(t/tn)+32*(warpid()/2)+4*(laneid()/16);
    const int col=64*(t%tn)+32*(warpid()%2)+laneid()%16;
    arch::f32x4 sum[4]{};
    for (int s=0; s<splits; ++s)
#pragma unroll
        for (int j=0; j<4; ++j)
            sum[j]+=partial[((s*gridDim.x+t)*4+j)*256+threadIdx.x];
#pragma unroll
    for (int j=0; j<4; ++j)
#pragma unroll
        for (int i=0; i<4; ++i) {
            const int u=row+16*(j/2)+i, v=col+16*(j%2);
            out[{u,v}]=narrow<D>((sum[j][i]*scale.left(u))*scale.right(v));
        }
    return;
}

inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
    return;
}

struct span {
    uintptr_t begin, end;
    template<class T> explicit span(matrix<T> x) {
        require(x.batch()==1 && x.depth()==1 && x.rows()>0 && x.cols()>0,
                "expected positive matrix dimensions");
        begin=reinterpret_cast<uintptr_t>(x.raw_ptr);
        const size_t bytes=size_t(x.rows())*x.cols()*sizeof(T);
        require(begin && begin%alignof(T)==0 && begin<=UINTPTR_MAX-bytes,
                "invalid matrix address");
        end=begin+bytes;
    }
    void check_device(int device) const {
        auto ptr=reinterpret_cast<void*>(begin);
        hipPointerAttribute_t attr{};
        HK_CHECK(hipPointerGetAttributes(&attr,ptr));
        require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected same GPU storage");
        hipDeviceptr_t base{};
        size_t bytes;
        HK_CHECK(hipMemGetAddressRange(&base,&bytes,ptr));
        require(begin>=uintptr_t(base) && end-uintptr_t(base)<=bytes,"matrix exceeds allocation");
        return;
    }
};

inline void validate(span out, std::initializer_list<span> inputs, hipStream_t stream) {
    for (auto x : inputs)
        require(x.end<=out.begin || out.end<=x.begin,"output must not overlap inputs or scales");
    int device;
    HK_CHECK(hipGetDevice(&device));
    if (stream) {
        hipDevice_t owner;
        HK_CHECK(hipStreamGetDevice(stream,&owner));
        require(owner==device,"stream device mismatch");
    }
    hipDeviceProp_t prop{};
    HK_CHECK(hipGetDeviceProperties(&prop,device));
    const std::string_view name=prop.gcnArchName;
    require(name.substr(0,name.find(':'))==arch::target && prop.warpSize==64,"expected gfx938 wave64");
    out.check_device(device);
    for (auto x : inputs) x.check_device(device);
    return;
}
} // namespace detail

// Dense OCP matrices. Scales are both 1x1 or respectively Mx1 and 1xN.
template<fp8_value A, fp8_value B, class D>
requires (std::is_same_v<D,bf16> || std::is_same_v<D,half> || std::is_same_v<D,float>)
inline void launch(matrix<A> a, matrix<B> bt, matrix<D> out,
                   matrix<float> scale_a, matrix<float> scale_b, hipStream_t stream=nullptr) {
    using detail::require;
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    require(m>0 && n>0 && k>0 && bt.cols()==k && out.rows()==m && out.cols()==n,
            "expected A[M,K], Bt[N,K] and out[M,N]");
    const bool tensor=scale_a.rows()==1 && scale_b.cols()==1;
    require(scale_a.cols()==1 && scale_b.rows()==1 &&
            (tensor || (scale_a.rows()==m && scale_b.cols()==n)), "invalid scale shapes");
    const int64_t tiles=(1+(m-1)/64)*int64_t(1+(n-1)/64);
    require(tiles<=INT_MAX,"FP8 grid too large");
    using detail::span;
    detail::validate(span(out),{span(a),span(bt),span(scale_a),span(scale_b)},stream);
    const detail::scales scale{scale_a.raw_ptr,scale_b.raw_ptr,!tensor};
    auto run=[&]<int M, int N, int BK, bool Tail=false>() {
        const int grid=int(tiles/((M/64)*(N/64)));
        if constexpr (M>64 && sizeof(D)==2) {
            if (uintptr_t(out.raw_ptr)%16==0) {
                detail::scaled<M,N,BK,true><<<grid,512,0,stream>>>(a,bt,out,scale,nullptr,1);
                HK_CHECK(hipGetLastError());
                return;
            }
        }
        detail::scaled<M,N,BK,false,Tail><<<grid,M==64 ? 256 : 512,0,stream>>>(a,bt,out,scale,nullptr,1);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (m%64 || n%64 || k%64) return run.template operator()<64,64,64,true>();
    if (k%128==0 && ((tiles<=4 && k>=4096) || (tiles<=32 && k>=8192))) {
        hipStreamCaptureStatus cap=hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream,&cap)!=hipSuccess || cap!=hipStreamCaptureStatusNone)
            return run.template operator()<64,64,128>();
        const int splits=std::min({16,256/int(tiles),k/512});
        require(tiles*splits<=INT_MAX,"Split-K grid too large");
        detail::Lease lease(stream,int(tiles)*splits);
        detail::scaled<64,64,128,false,false,true><<<int(tiles)*splits,256,0,stream>>>(
            a,bt,matrix<float>{},scale,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        detail::reduce<<<int(tiles),256,0,stream>>>(out,scale,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        lease.release();
        return;
    }
    if (tiles>=1024 && m%256==0 && n%128==0) return run.template operator()<256,128,64>();
    if (tiles>=256 && m%128==0 && n%128==0 && k%128==0) return run.template operator()<128,128,128>();
    if (k%128==0) return run.template operator()<64,64,128>();
    return run.template operator()<64,64,64>();
}
} // namespace hk_fp8
#endif
