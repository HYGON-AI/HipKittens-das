// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops_bwd/common.cuh"
#include "../ops_bwd/workspace.cuh"

namespace hk_ops::backward {
struct epsilon {
    float value;
    epsilon(float x=1.e-5f) : value(x) {}
    template<class U> requires std::is_same_v<U,bool>
    epsilon(U)=delete;
};

template<impl::activation T>
struct norm_options {
    epsilon eps{};
    tensor<T> residual, d_residual;
    tensor<float> rstd, mean;
    tensor<T> dw, db;
    tensor<float> dw_fp32, db_fp32;
};

namespace impl {
template<class T> struct norm_args {
    const T *x,*dy,*w,*res;
    T *dx,*dr;
    const float *rstd,*mean;
    void *dw,*db;
    int rows,d;
    bool fw,fb;
    float eps;
};

// All waves publish both reductions together. Each barrier also retires
// the previous read of the other bank before it can be overwritten.
template<int H>
__device__ inline float2 total2(float a, float b, float* sm) {
    a=wave_sum<H>(a);
    b=wave_sum<H>(b);
    if constexpr (H>64) {
        constexpr int W=H/64;
        if ((threadIdx.x&63)==0) {
            sm[threadIdx.x/64]=a;
            sm[W+threadIdx.x/64]=b;
        }
        __syncthreads();
        a=sm[0];
        b=sm[W];
#pragma unroll
        for (int w=1; w<W; ++w) {
            a+=sm[w];
            b+=sm[W+w];
        }
    }
    return {a,b};
}

template<class T, bool Aligned>
__device__ inline packet<T,8> load8(const T* x) {
    packet<T,8> z;
    if constexpr (Aligned) z.read(x);
    else __builtin_memcpy(z.v,x,sizeof(z.v));
    return z;
}
template<class T, bool Aligned>
__device__ inline packet<T,8> input(norm_args<T> p,size_t i) {
    auto u=load8<T,Aligned>(p.x+i);
    if (p.res) {
        auto r=load8<T,Aligned>(p.res+i);
#pragma unroll
        for (int k=0; k<8; ++k) u.set(k,u.get(k)+r.get(k));
    }
    return u;
}

template<class T,int N>
__device__ inline void column(void* ptr, bool fp, int j, const float (&v)[N]) {
    if (ptr) {
        if (fp) __builtin_memcpy(static_cast<float*>(ptr)+j,v,sizeof(v));
        else store<T,N,false>(static_cast<T*>(ptr)+j,v);
    }
    return;
}

template<class T,bool Aligned>
__device__ inline void gradient(norm_args<T> p, size_t i, packet<T,8> x, packet<T,8> dy,
                                packet<T,8> w, float4 s) {
    float z[8];
#pragma unroll
    for (int k=0; k<8; ++k)
        z[k]=(dy.get(k)*w.get(k)-s.z-(x.get(k)-s.x)*s.w)*s.y;
    store<T,8,Aligned>(p.dx+i,z);
    if (p.dr) store<T,8,Aligned>(p.dr+i,z);
    return;
}

template<class T,int H,int I,bool Layer,bool Fuse,bool Aligned>
__global__ __launch_bounds__(H) void norm_grad(norm_args<T> p,float* tmp,bool headers) {
    constexpr int W=H/64, J=I/8;
    __shared__ float sm[2][2*W];
    int t=threadIdx.x;
    packet<T,8> wt[J];
    float dw[J][8]={},db[J][8]={};
#pragma unroll
    for (int j=0; j<J; ++j) {
        int col=8*(t+j*H);
        if (col<p.d) wt[j]=load8<T,Aligned>(p.w+col);
    }
    unsigned phase=0;
    for (unsigned row=blockIdx.x; row<unsigned(p.rows); row+=gridDim.x) {
        size_t base=size_t(row)*p.d;
        packet<T,8> x[J],dy[J];
        float mean=0,gg=0;
#pragma unroll
        for (int j=0; j<J; ++j) {
            int col=8*(t+j*H);
            if (col<p.d) {
                x[j]=input<T,Aligned>(p,base+col);
                dy[j]=load8<T,Aligned>(p.dy+base+col);
                if constexpr (Layer) {
#pragma unroll
                    for (int k=0; k<8; ++k) {
                        if (!p.mean) mean+=x[j].get(k);
                        gg=fmaf(dy[j].get(k),wt[j].get(k),gg);
                    }
                }
            }
        }
        if constexpr (Layer) {
            if (p.mean) mean=p.mean[row];
            else {
                float2 y=total2<H>(mean,gg,sm[phase]);
                mean=y.x/p.d;
                gg=y.y;
            }
        }
        float dot=0,sq=0;
#pragma unroll
        for (int j=0; j<J; ++j) {
            if (8*(t+j*H)<p.d) {
#pragma unroll
                for (int k=0; k<8; ++k) {
                    float z=x[j].get(k)-mean;
                    if (!p.rstd) sq=fmaf(z,z,sq);
                    dot=fmaf(dy[j].get(k)*wt[j].get(k),z,dot);
                }
            }
        }
        // Recomputed LayerNorm alternates slots within one row. The single
        // barrier paths alternate slots between rows instead.
        bool twice=Layer && !p.rstd;
        float2 y=total2<H>(dot,p.rstd ? gg : sq,sm[phase^unsigned(twice)]);
        if (!twice) phase^=1;
        float inv=p.rstd ? p.rstd[row] : rsqrtf(y.y/p.d+p.eps);
        float4 stats={mean,inv,(p.rstd ? y.y : gg)/p.d,(y.x/p.d)*inv*inv};
#pragma unroll
        for (int j=0; j<J; ++j) {
            int col=8*(t+j*H);
            if (col<p.d) {
                if constexpr (Fuse) {
#pragma unroll
                    for (int k=0; k<8; ++k) {
                        float v=dy[j].get(k);
                        dw[j][k]=fmaf((x[j].get(k)-mean)*inv,v,dw[j][k]);
                        if constexpr (Layer) db[j][k]+=v;
                    }
                }
                // A graph without saved statistics borrows the first eight
                // outputs per 64 columns. Its sole owner fills them in node 2.
                if (!Fuse && headers && col%64==0)
                    __builtin_memcpy(p.dx+base+col,&stats,16);
                else gradient<T,Aligned>(p,base+col,x[j],dy[j],wt[j],stats);
            }
        }
    }
    if constexpr (Fuse) {
#pragma unroll
        for (int j=0; j<J; ++j) {
            int col=8*(t+j*H);
            if (col<p.d) {
                if (tmp) {
                    float* dest=tmp+blockIdx.x*p.d+col;
#pragma unroll
                    for (int k=0; k<8; k+=4) {
                        __builtin_memcpy(__builtin_assume_aligned(dest+k,16),dw[j]+k,16);
                        if constexpr (Layer)
                            __builtin_memcpy(__builtin_assume_aligned(dest+gridDim.x*p.d+k,16),db[j]+k,16);
                    }
                } else {
                    column<T>(p.dw,p.fw,col,dw[j]);
                    if constexpr (Layer) column<T>(p.db,p.fb,col,db[j]);
                }
            }
        }
    }
    return;
}

// One owner for each 64-column stripe. Store one scalar per lane and
// plane, then merge the row slices in a fixed order.
template<int N,bool Layer,class T>
__device__ inline void finish(norm_args<T> p,int col,float (&w)[N],float (&b)[N]) {
    constexpr int C=64/N;
    __shared__ float sm[Layer ? 2 : 1][N][256];
    int t=threadIdx.x;
#pragma unroll
    for (int k=0; k<N; ++k) {
        sm[0][k][t]=w[k];
        if constexpr (Layer) sm[1][k][t]=b[k];
    }
    __syncthreads();
    if (t<C && col<p.d) {
#pragma unroll
        for (int k=0; k<N; ++k) {
#pragma unroll 4
            for (int j=C; j<256; j+=C) {
                w[k]+=sm[0][k][t+j];
                if constexpr (Layer) b[k]+=sm[1][k][t+j];
            }
        }
        column<T>(p.dw,p.fw,col,w);
        if constexpr (Layer) column<T>(p.db,p.fb,col,b);
    }
    return;
}

template<class T,bool Layer>
__global__ __launch_bounds__(256) void col_reduce(norm_args<T> p,const float* tmp,int groups) {
    int col=64*blockIdx.x+4*(threadIdx.x%16);
    float w[4]={},b[4]={};
    if (col<p.d) {
        for (int g=threadIdx.x/16; g<groups; g+=16) {
            float u[4],v[4];
            __builtin_memcpy(u,__builtin_assume_aligned(tmp+g*p.d+col,16),16);
            if constexpr (Layer)
                __builtin_memcpy(v,__builtin_assume_aligned(tmp+(g+groups)*p.d+col,16),16);
#pragma unroll
            for (int k=0; k<4; ++k) {
                w[k]+=u[k];
                if constexpr (Layer) b[k]+=v[k];
            }
        }
    }
    finish<4,Layer>(p,col,w,b);
    return;
}

template<class T,bool Layer>
__global__ __launch_bounds__(256) void graph_cols(norm_args<T> p) {
    int stripe=64*blockIdx.x, col=stripe+8*(threadIdx.x%8);
    float w[8]={},b[8]={};
    for (unsigned row=threadIdx.x/8; row<unsigned(p.rows); row+=32) {
        if (col>=p.d) continue;
        size_t i=size_t(row)*p.d+col;
        auto x=input<T,false>(p,i);
        auto dy=load8<T,false>(p.dy+i);
        float4 s{};
        if (p.rstd) {
            if constexpr (Layer) s.x=p.mean[row];
            s.y=p.rstd[row];
        } else {
            // Each eight-lane team is wholly inside one wave. Complete the
            // identical loads before its first lane restores the borrowed dx.
            __builtin_memcpy(&s,p.dx+size_t(row)*p.d+stripe,16);
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            if (col==stripe) gradient<T,false>(p,i,x,dy,load8<T,false>(p.w+col),s);
        }
#pragma unroll
        for (int k=0; k<8; ++k) {
            float v=dy.get(k);
            w[k]=fmaf((x.get(k)-s.x)*s.y,v,w[k]);
            if constexpr (Layer) b[k]+=v;
        }
    }
    finish<8,Layer>(p,col,w,b);
    return;
}

inline void check_extra(tensor<float> a,int device) {
    if (!a) return;
    hipPointerAttribute_t attr{};
    HK_CHECK(hipPointerGetAttributes(&attr,a.data()));
    require(attr.type==hipMemoryTypeDevice && attr.device==device,"expected same GPU storage");
    hipDeviceptr_t base{};
    size_t bytes;
    HK_CHECK(hipMemGetAddressRange(&base,&bytes,a.data()));
    require(a.bytes()<=bytes && a.address()-uintptr_t(base)<=bytes-a.bytes(),"tensor exceeds allocation");
    return;
}

template<bool Layer,activation T>
inline void normalize(tensor<T> dout,tensor<T> x,tensor<T> w,tensor<T> dx,
                      const norm_options<T>& o,hipStream_t stream) {
    int rows=x.rows(),d=x.cols(),device;
    require(x.rank()>=2 && x.matches(dout) && x.matches(dx),"expected matching row tensors");
    require(d%16==0 && d<=8192,"invalid normalization width");
    require(o.eps.value>0 && std::isfinite(o.eps.value),"expected positive finite epsilon");
    require(!o.residual || o.residual.matches(x),"invalid residual");
    require(!o.d_residual || o.d_residual.matches(x),"invalid residual gradient");
    require(w.rank()==1 && w.cols()==d,"invalid weight");
    require(!(o.dw && o.dw_fp32) && !(o.db && o.db_fp32),"duplicate column output");
    require(Layer || (!o.mean && !o.db && !o.db_fp32),"unexpected RMS statistic or bias gradient");
    if constexpr (Layer) require(bool(o.mean)==bool(o.rstd),"provide both mean and rstd");
    auto stats=[&](tensor<float> v) {
        if (!v || (v.rank()==1 && v.cols()==rows)) return;
        require(v.rank()==x.rank()-1,"invalid statistic rank");
        for (int i=0; i<v.rank(); ++i) require(v.dim(i)==x.dim(i),"invalid statistic shape");
        return;
    };
    stats(o.rstd);
    stats(o.mean);
    auto cols=[&](auto a) { return !a || (a.rank()==1 && a.cols()==d); };
    require(cols(o.dw) && cols(o.db) && cols(o.dw_fp32) && cols(o.db_fp32),"invalid column gradient");
    HK_CHECK(hipGetDevice(&device));
    bool aligned=detail::validate<T>(stream,{x,dout,w,o.residual},{dx,o.d_residual,o.dw,o.db},{},device);
    auto disjoint=[](auto a,auto b) {
        require(!a || !b || a.address()+a.bytes()<=b.address() || b.address()+b.bytes()<=a.address(),
                "output buffers must not overlap");
        return;
    };
    for (auto a : {o.rstd,o.mean,o.dw_fp32,o.db_fp32}) {
        check_extra(a,device);
        for (auto b : {dx,o.d_residual,o.dw,o.db}) disjoint(a,b);
    }
    for (auto a : {o.dw_fp32,o.db_fp32}) {
        for (auto b : {x,dout,w,o.residual}) disjoint(a,b);
        disjoint(a,o.mean);
        disjoint(a,o.rstd);
    }
    disjoint(o.dw_fp32,o.db_fp32);
    norm_args<T> p{x.data(),dout.data(),w.data(),o.residual.data(),dx.data(),o.d_residual.data(),
                   o.rstd.data(),o.mean.data(),o.dw_fp32 ? (void*)o.dw_fp32.data() : o.dw.data(),
                   o.db_fp32 ? (void*)o.db_fp32.data() : o.db.data(),rows,d,
                   bool(o.dw_fp32),bool(o.db_fp32),o.eps.value};
    bool grad=p.dw || p.db;
    hipStreamCaptureStatus cap=hipStreamCaptureStatusNone;
    if (grad && rows>1) HK_CHECK(hipStreamIsCapturing(stream,&cap));
    bool graph=cap!=hipStreamCaptureStatusNone;
    int cu=detail::checked_cu(device);
    size_t bytes=size_t(d)*(Layer ? 2 : 1)*sizeof(float);
    // Retain parallelism on small batches, then amortize the partial writes.
    int capacity=int(pool::slot_bytes/bytes);
    int target=rows>=4096 && capacity>=4*cu ? 4*cu : 2*cu;
    int groups=rows<=4 ? 1 : std::min({rows,std::max(cu,rows/2),target,capacity});
    auto enqueue=[&](float* tmp) {
        auto issue=[&]<int H,int I,bool Aligned=true>() {
            if (grad && !graph)
                norm_grad<T,H,I,Layer,true,Aligned><<<groups,H,0,stream>>>(p,tmp,false);
            else norm_grad<T,H,I,Layer,false,Aligned><<<rows,H,0,stream>>>(p,nullptr,graph && !p.rstd);
            return;
        };
        if (!aligned) issue.template operator()<512,16,false>();
        else if (d<=512) issue.template operator()<64,8>();
        else if (d<=1024) issue.template operator()<128,8>();
        else if (d<=2048) issue.template operator()<256,8>();
        else if (d<=4096) issue.template operator()<256,16>();
        else issue.template operator()<512,16>();
        HK_CHECK(hipGetLastError());
        if (graph) graph_cols<T,Layer><<<(d+63)/64,256,0,stream>>>(p);
        else if (tmp) col_reduce<T,Layer><<<(d+63)/64,256,0,stream>>>(p,tmp,groups);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (grad && !graph && groups>1) {
        pool::PoolLease lease(stream,bytes*groups);
        enqueue(lease.data());
        lease.release();
    } else enqueue(nullptr);
    return;
}
} // namespace impl

template<impl::activation T>
inline void rmsnorm(tensor<T> dout,tensor<T> x,tensor<T> weight,tensor<T> dx,
                    norm_options<T> options={},hipStream_t stream=nullptr) {
    impl::normalize<false>(dout,x,weight,dx,options,stream);
    return;
}

template<impl::activation T>
inline void layernorm(tensor<T> dout,tensor<T> x,tensor<T> weight,tensor<T> dx,
                      norm_options<T> options={},hipStream_t stream=nullptr) {
    impl::normalize<true>(dout,x,weight,dx,options,stream);
    return;
}
} // namespace hk_ops::backward
