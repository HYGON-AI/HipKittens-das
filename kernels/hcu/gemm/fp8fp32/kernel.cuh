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

enum class group_k : int { k128=128, k128_col_a=129 };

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

// In the small, masked and split kernels the layout is uniform at runtime.
// Full tiles specialize it so block scales can be read once per wave.
enum class layout { dynamic, block, column_a, blocks, vectors };

struct group_scales {
    const float *a, *b;
    int kg;
    layout mode;
};

template<layout Mode, int M, int BK, bool Tail=false, bool Split=false,
         fp8_value A, fp8_value B, class D, int Threads=(M==64 ? 256 : 512)>
__global__ __launch_bounds__(Threads,1)
void grouped(matrix<A> a, matrix<B> bt, matrix<D> out, group_scales scale,
             arch::f32x4* partial, int splits) {
    constexpr int R=32, C=M/2, panels=BK/64;
    static_assert(M==128 ? (Mode!=layout::dynamic && BK==64 && !Tail && !Split)
                         : (M==64 && Mode==layout::dynamic && BK==(Tail ? 64 : 128)));
    static_assert(!Split || !Tail);
    __shared__ panel<A> as[panels][M/64];
    __shared__ panel<B> bs[panels][M/64];
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    const int tm=1+(m-1)/M, tn=1+(n-1)/M;
    int t=blockIdx.x, start=0, end=k;
    if constexpr (Split) {
        const int part=t/(tm*tn);
        t%=tm*tn;
        start=int(int64_t(k/128)*part/splits)*128;
        end=int(int64_t(k/128)*(part+1)/splits)*128;
    }
    int x=t/tn, y=t%tn;
    if constexpr (M==128) {
        if (tm%4==0) {
            x=t/(4*tn)*4+t%4;
            y=t/4%tn;
        }
    }
    // Leave full-tile LDS addressing in VALU. Broadcasting the wave id
    // hoists separate per-fragment addresses across the entire K loop.
    const int warp=M==128 ? warpid() : __builtin_amdgcn_readfirstlane(warpid());
    const int mi=warp/2*R, ni=warp%2*C;
    const int row=x*M+mi, col=y*M+ni;
    using tile=rt_fl<R,C,col_l>;
    tile acc{}, local{};
    auto u=[&](int lane, int r) { return row+16*(r/4)+4*(lane/16)+r%4; };
    auto v=[&](int lane, int j) { return col+16*j+lane%16; };
    auto merge=[&](int g) {
        // Form scale offsets here, independently of the epilogue indices.
        int lane=laneid();
        if constexpr (M==128) asm volatile("" : "+v"(lane));
        const auto mode=Mode==layout::dynamic ? scale.mode : Mode;
        const bool per_column=mode==layout::vectors;
        float sa[R/4], sb[C/16];
#pragma unroll
        for (int i=0; i<R/4; ++i) {
            const int r=u(lane,i);
            const int index=mode==layout::blocks ? (M==128 ? x : row/128) : r;
            const int64_t pos=mode==layout::column_a ? int64_t(g)*m+r : int64_t(index)*scale.kg+g;
            sa[i]=(!Tail || r<m) ? scale.a[pos] : 0.f;
        }
#pragma unroll
        for (int j=0; j<C/16; ++j) {
            const int c=v(lane,j);
            const int index=per_column ? c : (M==128 ? y : col/128);
            sb[j]=(!Tail || c<n) ? scale.b[int64_t(index)*scale.kg+g] : 0.f;
        }
        // Each wave stays inside one 128-column block. Only G128 varies by column.
#pragma unroll
        for (int i=0; i<R/4; ++i) {
            const float factor=sa[i]*sb[0];
#pragma unroll
            for (int j=0; j<C/16; ++j) {
                auto& dst=acc.tiles[i/4][j].slot(i%4);
                const float src=local.tiles[i/4][j].slot(i%4);
                dst=__builtin_fmaf(src,per_column ? sa[i]*sb[j] : factor,dst);
            }
        }
        return;
    };
    transfer<A,M,Threads,Tail> next_a[panels];
    transfer<B,M,Threads,Tail> next_b[panels];
    auto prefetch=[&](int j) {
#pragma unroll
        for (int p=0; p<panels; ++p) {
            next_a[p].fetch(a,x*M,j+64*p);
            next_b[p].fetch(bt,y*M,j+64*p);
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
    const int steps=1+(end-start-1)/BK;
    auto consume=[&](int step) {
#pragma unroll
        for (int j=0; j<BK; j+=32) {
            rt<A,R,32> av;
            rt<B,C,32> bv;
            read(av,as[j/64],mi,j%64);
            read(bv,bs[j/64],ni,j%64);
            if (j==0 && (BK==128 || step%2==0)) {
                tile zero{};
                mma_ABt(local,av,bv,zero);
            } else mma_ABt(local,av,bv,local);
        }
        // Commit a short final group once, without a synthetic zero panel.
        if (BK==128 || step%2==1 || step+1==steps)
            merge(start/128+step/(128/BK));
        return;
    };
    prefetch(start);
    commit();
    __syncthreads();
#pragma unroll 1
    for (int step=1; step<steps; ++step) {
        prefetch(start+step*BK);
        arch::schedule_boundary();
        consume(step-1);
        arch::schedule_boundary();
        __syncthreads();
        commit();
        __syncthreads();
    }
    consume(steps-1);
    if constexpr (Split) {
#pragma unroll
        for (int i=0; i<4; ++i)
            partial[(blockIdx.x*4+i)*256+threadIdx.x] =
                std::bit_cast<arch::f32x4>(acc.tiles[i/2][i%2].data);
    } else {
#pragma unroll
        for (int i=0; i<R/4; ++i)
#pragma unroll
            for (int j=0; j<C/16; ++j)
                if (!Tail || (u(laneid(),i)<m && v(laneid(),j)<n))
                    out[{u(laneid(),i),v(laneid(),j)}]=narrow<D>(acc.tiles[i/4][j].slot(i%4));
    }
    return;
}

template<class D>
__global__ void finalize(matrix<D> out, const arch::f32x4* partial, int splits) {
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
            out[{u,v}]=narrow<D>(sum[j][i]);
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

// A column-major [M,kg] scale is passed as a dense physical [kg,M] matrix.
template<fp8_value A, fp8_value B, class D>
requires (std::is_same_v<D,bf16> || std::is_same_v<D,half> || std::is_same_v<D,float>)
inline void launch(matrix<A> a, matrix<B> bt, matrix<D> out,
                   matrix<float> scale_a, matrix<float> scale_b, group_k tag,
                   hipStream_t stream=nullptr) {
    using detail::require;
    using detail::layout;
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    require(m>0 && n>0 && k>0 && bt.cols()==k && out.rows()==m && out.cols()==n,
            "expected A[M,K], Bt[N,K] and out[M,N]");
    const int mg=1+(m-1)/128, ng=1+(n-1)/128, kg=1+(k-1)/128;
    require(scale_b.cols()==kg,"expected one scale per K group");
    layout mode;
    if (tag==group_k::k128_col_a) {
        require(scale_a.rows()==kg && scale_a.cols()==m && scale_b.rows()==ng,
                "expected physical scales [kg,M] and [ng,kg]");
        mode=layout::column_a;
    } else {
        require(tag==group_k::k128 && scale_a.cols()==kg,"invalid K grouping");
        const int r=scale_a.rows(), c=scale_b.rows();
        if (r==m && c==ng) mode=layout::block;
        else if (r==mg && c==ng) mode=layout::blocks;
        else if (r==m && c==n) mode=layout::vectors;
        else throw std::invalid_argument("invalid grouped scale shapes");
    }
    const int64_t tiles=(1+(m-1)/64)*int64_t(1+(n-1)/64);
    require(tiles<=INT_MAX,"FP8 grid too large");
    using detail::span;
    detail::validate(span(out),{span(a),span(bt),span(scale_a),span(scale_b)},stream);
    const detail::group_scales scale{scale_a.raw_ptr,scale_b.raw_ptr,kg,mode};
    auto small=[&]<bool Tail>() {
        detail::grouped<layout::dynamic,64,Tail ? 64 : 128,Tail><<<int(tiles),256,0,stream>>>(
            a,bt,out,scale,nullptr,1);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (m%64 || n%64 || k%64) return small.template operator()<true>();
    if (k%128==0 && ((tiles<=4 && k>=4096) || (tiles<=32 && k>=8192))) {
        hipStreamCaptureStatus cap=hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream,&cap)!=hipSuccess || cap!=hipStreamCaptureStatusNone)
            return small.template operator()<false>();
        const int splits=std::min({16,256/int(tiles),k/512});
        detail::Lease lease(stream,int(tiles)*splits);
        detail::grouped<layout::dynamic,64,128,false,true><<<int(tiles)*splits,256,0,stream>>>(
            a,bt,matrix<float>{},scale,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        detail::finalize<<<int(tiles),256,0,stream>>>(out,lease.data(),splits);
        HK_CHECK(hipGetLastError());
        lease.release();
        return;
    }
    int threshold=384;
    if (mode==layout::blocks && std::is_same_v<D,bf16>) threshold=256;
    if (mode==layout::vectors) threshold=512;
    if (m%128 || n%128 || tiles<threshold) {
        if (k%128) return small.template operator()<true>();
        return small.template operator()<false>();
    }
    auto run=[&]<layout Mode>() {
        detail::grouped<Mode,128,64><<<int(tiles/4),512,0,stream>>>(a,bt,out,scale,nullptr,1);
        HK_CHECK(hipGetLastError());
        return;
    };
    switch (mode) {
        case layout::block: return run.template operator()<layout::block>();
        case layout::column_a: return run.template operator()<layout::column_a>();
        case layout::blocks: return run.template operator()<layout::blocks>();
        case layout::vectors: return run.template operator()<layout::vectors>();
        default: throw std::invalid_argument("invalid group layout");
    }
}

// Preserve tensor and rowwise scales when K has only one group.
template<fp8_value A, fp8_value B, class D>
requires (std::is_same_v<D,bf16> || std::is_same_v<D,half> || std::is_same_v<D,float>)
inline void launch(matrix<A> a, matrix<B> bt, matrix<D> out,
                   matrix<float> scale_a, matrix<float> scale_b, hipStream_t stream=nullptr) {
    using detail::require;
    const int m=a.rows(), n=bt.rows(), k=a.cols();
    require(m>0 && n>0 && k>0 && bt.cols()==k && out.rows()==m && out.cols()==n,
            "expected A[M,K], Bt[N,K] and out[M,N]");
    // Instantiate the original kernels first, preserving their code generation.
    if (k<=128 || scale_a.cols()!=1+(k-1)/128 || scale_b.cols()!=scale_a.cols()) {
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
    return launch(a,bt,out,scale_a,scale_b,group_k::k128,stream);
}
} // namespace hk_fp8
#endif
