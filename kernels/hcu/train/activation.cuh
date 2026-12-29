// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_train {
enum class activation { silu, gelu, tanh };
namespace detail {
struct response { float y,grad; };
__device__ inline response evaluate(float x,activation act) {
    if (act==activation::silu) {
        if (x<-104.f) return {__builtin_copysignf(0.f,x),-0.f};
        if (x>20.f) return {x,1.f};
        float t=exp_negative(-fabsf(x));
        float s=(x<0.f ? t : 1.f)/(1.f+t);
        float v=silu(x);
        return {v,s+v*(1.f-s)};
    }
    // Apply the limiting derivative before cubing large BF16 arguments.
    if (x>16.f) return {x,1.f};
    if (x<-16.f) return {-0.f,-0.f};
    if (act==activation::gelu) {
        float c=.5f*erfcf(-x*.7071067811865475f);
        return {x*c,c+x*.3989422804014327f*exp_negative(-.5f*x*x)};
    }
    float z=.7978845608028654f*x*(1.f+.044715f*x*x);
    float t=tanhf(z);
    if (fabsf(t)==1.f) return t>0 ? response{x,1.f} : response{-0.f,0.f};
    float c=.5f*(1.f+t);
    return {x*c,c+.3989422804014327f*x*(1.f+.134145f*x*x)*(1.f-t*t)};
}

template<narrow T,int V>
__global__ void gated(const T* gate,const T* up,const T* grad,T* y,T* du,
                      size_t width,size_t count,bool packed,activation act) {
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<count;i+=gridDim.x*256) {
        size_t off=i*V,j=packed ? off+off/width*width : off;
        auto a=load<T,V>(gate+j),b=load<T,V>(up+j);
        vec<T,V> d{};
        if (grad) d=load<T,V>(grad+off);
#pragma unroll
        for (int l=0;l<V;++l) {
            auto f=evaluate(float(a.v[l]),act);
            float u=float(b.v[l]);
            if (grad) {
                float h=float(d.v[l]);
                a.v[l]=cast<T>(h*f.grad*u);
                b.v[l]=cast<T>(h*f.y);
            } else a.v[l]=cast<T>(f.y*u);
        }
        store(y+(grad ? j : off),a);
        if (grad) store(du+j,b);
    }
    return;
}

template<narrow T>
inline void launch_glu(view<T> gate,view<T> up,view<T> grad,view<T> y,view<T> du,
                       activation act,launch_context ctx) {
    auto x=gate.get(),u=up.get(),g=grad.get(),o=y.get(),v=du.get();
    bool packed=!u.rank;
    require(act==activation::silu || act==activation::gelu || act==activation::tanh,"bad activation");
    dense({x,u,g,o,v});
    require(x.rank && (!u.rank || u.same(x)),"incompatible GLU inputs");
    auto shape=x;
    int& last=shape.d[x.rank-1];
    if (packed) {
        require(last%2==0,"packed width must be even");
        last/=2;
    }
    require(g.rank ? (g.same(shape) && o.same(x) && v.same(u)) : (o.same(shape) && !v.rank),
            "bad gradient or GLU output");
    ctx.validate({x,u,g},{o,v});
    size_t n=x.bytes/sizeof(T)/(packed ? 2 : 1);
    auto a=x.template as<T>(),b=packed ? a+last : u.template as<T>();
    auto out=o.template as<T>(),r=packed && g.rank ? out+last : v.template as<T>();
    auto d=g.template as<T>();
    bool full=last%8==0 && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(d)|uintptr_t(out)|uintptr_t(r))&15);
    if (full) gated<T,8><<<grid((n/8+255)/256),256,0,ctx.stream>>>(a,b,d,out,r,last,n/8,packed,act);
    else gated<T,1><<<grid((n+255)/256),256,0,ctx.stream>>>(a,b,d,out,r,last,n,packed,act);
    HK_CHECK(hipGetLastError());
    return;
}

// The same reduction handles bias gradients and a broadcast BMM operand.
// Each lane sums a column in increasing batch order.
template<narrow T>
__global__ void combine(const T* a,const T* b,T* y,size_t n,size_t period) {
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x;i<(b ? n : period);i+=gridDim.x*256) {
        float v=float(a[n==1 ? 0 : i]);
        if (b) v+=float(b[i%period]);
        else for (size_t j=i+period;j<n;j+=period) v+=float(a[j]);
        y[i]=cast<T>(v);
    }
    return;
}
template<narrow T>
inline void launch_combine(view<T> a,view<T> b,view<T> out,launch_context ctx) {
    auto x=a.get(),z=b.get(),y=out.get();
    dense({x,z,y});
    auto small=z.rank ? z : y;
    require(y.rank && (!z.rank || x.same(y)) && ((x.rank==1 && x.d[0]==1 && !z.rank) || (x.rank>=small.rank &&
            std::equal(small.d,small.d+small.rank,x.d+x.rank-small.rank))),"incompatible trailing axes");
    ctx.validate({x,z},{y});
    size_t n=x.bytes/sizeof(T),d=small.bytes/sizeof(T);
    combine<<<grid(((z.rank ? n : d)+255)/256),256,0,ctx.stream>>>(
        x.template as<T>(),z.template as<T>(),y.template as<T>(),n,d);
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace detail

template<detail::narrow T>
inline void glu(view<T> gate,view<T> up,view<T> out,activation act,hipStream_t st=nullptr) {
    detail::launch_glu(gate,up,{},out,{},act,{st});
    return;
}
template<detail::narrow T>
inline void glu_backward(view<T> grad,view<T> gate,view<T> up,view<T> dg,view<T> du,
                         activation act,hipStream_t st=nullptr) {
    detail::require(grad.get().rank,"missing upstream gradient");
    detail::launch_glu(gate,up,grad,dg,du,act,{st});
    return;
}
template<detail::narrow T>
inline void combine(view<T> a,view<T> b,view<T> out,hipStream_t st=nullptr) {
    detail::launch_combine(a,b,out,{st});
    return;
}
} // namespace hk_train
