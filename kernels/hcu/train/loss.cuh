// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_train {
struct options {
    int64_t ignore_index=-100;
    float smoothing=0, z_loss=0;
};
namespace detail {
template<class T> concept real=narrow<T> || std::is_same_v<T,float>;
template<class I> concept label=std::is_same_v<I,int> || std::is_same_v<I,int64_t>;
struct labels {
    const void* data;
    bool wide;
    int vocab;
    int64_t ignore;
    __device__ int operator()(size_t i) const {
        int64_t t=wide ? static_cast<const int64_t*>(data)[i] : static_cast<const int*>(data)[i];
        return t!=ignore && uint64_t(t)<unsigned(vocab) ? int(t) : -1;
    }
};

template<bool Max=false,int W=64>
__device__ inline float reduce(float x) {
#pragma unroll
    for (int i=W/2;i;i/=2) {
        float y=__shfl_xor(x,i,W);
        x=Max ? fmaxf(x,y) : x+y;
    }
    return x;
}

// An empty partial has weight zero, even when the other partial is empty.
__device__ inline float shift(float m,float top) {
    if (top==-INFINITY) return 0.f;
    return m==top ? 1.f : exp_negative(m-top);
}

template<real T,int V>
__global__ void online(const T* x,size_t pitch,labels ids,float* loss,float* lse,
                       size_t rows,float eps,float z) {
    __shared__ float sm[4][4];
    int wave=threadIdx.x/64,lane=laneid();
    for (size_t r=blockIdx.x;r<rows;r+=gridDim.x) {
        int target=ids(r);
        float top=-INFINITY,d=0,sum=0,truth=0;
        for (size_t c=threadIdx.x*V;c<unsigned(ids.vocab);c+=256*V) {
            auto v=load<T,V>(x+r*pitch+c);
            float t=top;
#pragma unroll
            for (int j=0;j<V;++j) {
                float a=float(v.v[j]);
                t=fmaxf(t,a);
                if (eps!=0) sum+=a;
                if (c+j==unsigned(target)) truth=a;
            }
            d*=shift(top,t);
#pragma unroll
            for (int j=0;j<V;++j) d+=shift(float(v.v[j]),t);
            top=t;
        }
        float m=reduce<true>(top);
        d=reduce(d*shift(top,m));
        sum=reduce(sum);
        truth=reduce(truth);
        __syncthreads();
        if (!lane) {
            sm[0][wave]=m;
            sm[1][wave]=d;
            sm[2][wave]=sum;
            sm[3][wave]=truth;
        }
        __syncthreads();
        if (threadIdx.x<4) {
            float u=sm[0][lane],a=reduce<true,4>(u);
            float norm=logf(reduce<false,4>(sm[1][lane]*shift(u,a)));
            float g=reduce<false,4>(sm[3][lane]);
            float avg=reduce<false,4>(sm[2][lane])/ids.vocab;
            float l=a+norm;
            if (!lane) {
                lse[r]=l;
                float base=INFINITY;
                if (a!=-INFINITY && g!=-INFINITY) {
                    base=(a-g)+norm;
                    if (eps!=0) base+=eps*(g-avg);
                    if (z!=0) base+=z*l*l;
                }
                loss[r]=target<0 ? 0.f : base;
            }
        }
    }
    return;
}

template<real T,int V>
__global__ void derivative(const T* x,size_t pitch,labels ids,const float* grad,const float* lse,
                           T* dx,size_t dy,size_t tasks,unsigned tiles,float eps,float z) {
    for (size_t t=blockIdx.x;t<tasks;t+=gridDim.x) {
        size_t r=t/tiles,c=(t%tiles*256+threadIdx.x)*V;
        if (c>=unsigned(ids.vocab)) continue;
        int target=ids(r);
        auto v=load<T,V>(x+r*pitch+c);
        float l=lse[r],g=grad[r],factor=z==0 || l==-INFINITY ? 1.f : 1.f+2.f*z*l;
#pragma unroll
        for (int j=0;j<V;++j) {
            float prob=l==-INFINITY ? 0.f : exp_negative(float(v.v[j])-l);
            float y=factor*prob-eps/ids.vocab-(unsigned(target)==c+j ? 1.f-eps : 0.f);
            v.v[j]=cast<T>(target<0 ? 0.f : g*y);
        }
        store(dx+r*dy+c,v);
    }
    return;
}

template<real T,label I>
inline void loss_op(view<T> x,view<I> ids,view<float> w,view<float> lse,view<T> dx,
                    options opt,launch_context ctx) {
    auto a=x.get(),b=ids.get(),l=w.get(),s=lse.get(),y=dx.get();
    int m=a.d[0],n=a.d[1];
    require(a.rank==2 && a.stride>=unsigned(n) && b.matches({m}) && l.matches({m}) &&
            s.matches({m}),"invalid logit, target or loss shape");
    dense({b,l,s});
    require(opt.smoothing>=0 && opt.smoothing<1 && std::isfinite(opt.z_loss) &&
            opt.z_loss>=0,"invalid smoothing or z_loss");
    bool backward=y.rank;
    if (backward) {
        require(y.same(a) && y.stride>=unsigned(n),"bad gradient dimensions");
        if (a.ptr==y.ptr) {
            require(a.stride==y.stride,"in-place pitch mismatch");
            ctx.validate({b,l,s},{y});
        } else ctx.validate({a,b,l,s},{y});
    } else ctx.validate({a,b},{l,s});
    labels index{b.ptr,sizeof(I)==8,n,opt.ignore_index};
    auto launch=[&]<int V>() {
        if (backward) {
            unsigned tiles=(n-1)/(256*V)+1;
            derivative<T,V><<<grid(size_t(m)*tiles),256,0,ctx.stream>>>(
                a.template as<T>(),a.stride,index,l.as<float>(),s.as<float>(),y.template as<T>(),
                y.stride,size_t(m)*tiles,tiles,opt.smoothing,opt.z_loss);
        } else online<T,V><<<grid(m),256,0,ctx.stream>>>(
            a.template as<T>(),a.stride,index,l.as<float>(),s.as<float>(),m,opt.smoothing,opt.z_loss);
        HK_CHECK(hipGetLastError());
        return;
    };
    if (!((uintptr_t(a.ptr)|uintptr_t(y.ptr)|(a.stride*sizeof(T))|(y.stride*sizeof(T))|
           (size_t(n)*sizeof(T)))&15)) launch.template operator()<16/sizeof(T)>();
    else launch.template operator()<1>();
    return;
}

// Fixed-order scalar loss reduction. Save a divisor for the backward broadcast.
template<int=0> __global__ void aggregate(const float* x,labels ids,size_t rows,float* y,float* divisor,bool mean) {
    float sum=0;
    unsigned count=0;
    for (size_t r=laneid();r<rows;r+=64) {
        sum+=x[r];
        count+=ids(r)>=0;
    }
    sum=reduce(sum);
    for (int i=32;i;i/=2) count+=__shfl_xor(count,i,64);
    if (!laneid()) {
        float d=mean && count ? float(count) : 1.f;
        *divisor=d;
        *y=sum/d;
    }
    return;
}
template<int=0> __global__ void expand_loss(const float* g,const float* d,float* dst,size_t rows) {
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<rows;i+=gridDim.x*256) dst[i]=d ? *g / *d : *g;
    return;
}

template<label I>
inline void totals(view<float> loss,view<I> ids,int n,int64_t ignore,view<float> value,
                   view<float> divisor,bool mean,launch_context ctx) {
    auto a=loss.get(),b=ids.get(),v=value.get(),d=divisor.get();
    dense({a,b,v,d});
    require(n>0 && a.rank==1 && a.same(b) && v.matches({1}) && d.matches({1}),"bad loss reduction");
    ctx.validate({a,b},{v,d});
    labels l{b.ptr,sizeof(I)==8,n,ignore};
    aggregate<><<<1,64,0,ctx.stream>>>(a.as<float>(),l,a.d[0],v.as<float>(),d.as<float>(),mean);
    HK_CHECK(hipGetLastError());
    return;
}
inline void broadcast(view<float> g,view<float> div,view<float> dst,launch_context ctx) {
    auto a=g.get(),d=div.get(),y=dst.get();
    dense({a,d,y});
    require(a.matches({1}) && (!d.rank || d.matches({1})) && y.rank==1,"bad scalar loss gradient");
    ctx.validate({a,d},{y});
    expand_loss<><<<grid((y.d[0]+255u)/256),256,0,ctx.stream>>>(a.as<float>(),d.as<float>(),y.as<float>(),y.d[0]);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail

template<detail::real T,detail::label I>
inline void cross_entropy(view<T> x,view<I> ids,view<float> loss,view<float> lse,
                          options opt={},hipStream_t st=nullptr) {
    detail::loss_op(x,ids,loss,lse,{},opt,{st});
    return;
}
template<detail::real T,detail::label I>
inline void cross_entropy_backward(view<float> grad,view<T> x,view<I> ids,view<float> lse,view<T> dx,
                                   options opt={},hipStream_t st=nullptr) {
    detail::require(dx.get().rank,"missing gradient output");
    detail::loss_op(x,ids,grad,lse,dx,opt,{st});
    return;
}
} // namespace hk_train
