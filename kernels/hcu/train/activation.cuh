// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_train {
enum class activation { silu, gelu, tanh };
namespace detail {
struct response { float y,grad; };
template<bool Backward,activation Act>
__device__ inline response evaluate(float x) {
    if constexpr (Act==activation::silu) {
        if (x<-104.f) return {__builtin_copysignf(0.f,x),-0.f};
        if (x>20.f) return {x,1.f};
        if constexpr (!Backward) return {silu(x),0};
        float t=exp_negative(-fabsf(x));
        float s=(x<0.f ? t : 1.f)/(1.f+t);
        float v=silu(x);
        return {v,s+v*(1.f-s)};
    }
    // Apply the limiting derivative before cubing large BF16 arguments.
    if (x>16.f) return {x,1.f};
    if (x<-16.f) return {-0.f,-0.f};
    if constexpr (Act==activation::gelu) {
        float c=.5f*erfcf(-x*.7071067811865475f);
        if constexpr (!Backward) return {x*c,0};
        return {x*c,c+x*.3989422804014327f*exp_negative(-.5f*x*x)};
    }
    float z=.7978845608028654f*x*(1.f+.044715f*x*x);
    float t=tanhf(z);
    if (fabsf(t)==1.f) return t>0 ? response{x,1.f} : response{-0.f,0.f};
    float c=.5f*(1.f+t);
    if constexpr (!Backward) return {x*c,0};
    return {x*c,c+.3989422804014327f*x*(1.f+.134145f*x*x)*(1.f-t*t)};
}

// Grid y indexes logical rows. An unpacked tensor is a single flat row.
template<narrow T,int V,bool Backward,bool Packed,activation Act>
__global__ void gated(const T* gate,const T* up,const T* grad,T* y,T* du,
                      size_t width,size_t rows) {
    constexpr int U=V==8 && Act==activation::silu ? 2 : 1;
    for (size_t row=blockIdx.y;row<rows;row+=gridDim.y)
        for (size_t col=size_t(blockIdx.x)*256*V*U+threadIdx.x*V;col<width;
             col+=size_t(gridDim.x)*256*V*U) {
            vec<T,V> a[U],b[U],d[U];
            size_t input=row*(Packed ? 2 : 1)*width,output=row*width;
#pragma unroll
            for (int i=0;i<U;++i) {
                size_t c=col+i*256*V;
                if (c>=width) continue;
                a[i]=load<T,V>(gate+input+c);
                b[i]=load<T,V>(up+input+c);
                if constexpr (Backward) d[i]=load<T,V>(grad+output+c);
            }
#pragma unroll
            for (int i=0;i<U;++i) {
                size_t c=col+i*256*V;
                if (c>=width) continue;
#pragma unroll
                for (int l=0;l<V;++l) {
                    auto f=evaluate<Backward,Act>(float(a[i].v[l]));
                    float u=float(b[i].v[l]);
                    if constexpr (Backward) {
                        float h=float(d[i].v[l]);
                        a[i].v[l]=cast<T>(h*f.grad*u);
                        b[i].v[l]=cast<T>(h*f.y);
                    } else a[i].v[l]=cast<T>(f.y*u);
                }
                store(y+(Backward ? input : output)+c,a[i]);
                if constexpr (Backward) store(du+input+c,b[i]);
            }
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
    size_t width=packed ? size_t(last) : n,rows=n/width;
    auto select=[&]<int V,bool Backward,bool Packed>() {
        auto run=[&]<activation Act>() {
            constexpr int U=V==8 && Act==activation::silu ? 2 : 1;
            dim3 dims(grid((width-1)/(256*V*U)+1),grid(rows));
            gated<T,V,Backward,Packed,Act><<<dims,256,0,ctx.stream>>>(a,b,d,out,r,width,rows);
            return;
        };
        if (act==activation::silu) run.template operator()<activation::silu>();
        else if (act==activation::gelu) run.template operator()<activation::gelu>();
        else run.template operator()<activation::tanh>();
        return;
    };
    auto dispatch=[&]<int V>() {
        if (packed) {
            if (d) select.template operator()<V,true,true>();
            else select.template operator()<V,false,true>();
        } else {
            if (d) select.template operator()<V,true,false>();
            else select.template operator()<V,false,false>();
        }
        return;
    };
    if (full) dispatch.template operator()<8>();
    else dispatch.template operator()<1>();
    HK_CHECK(hipGetLastError());
    return;
}

template<narrow T,int V>
__global__ void add(const T* a,const T* b,T* y,size_t rows,size_t width) {
    for (size_t r=blockIdx.y;r<rows;r+=gridDim.y)
        for (size_t c=(size_t(blockIdx.x)*256+threadIdx.x)*V;c<width;c+=gridDim.x*256*V) {
            size_t i=r*width+c;
            auto u=load<T,V>(a+i),v=load<T,V>(b+c);
#pragma unroll
            for (int j=0;j<V;++j) u.v[j]=cast<T>(float(u.v[j])+float(v.v[j]));
            store(y+i,u);
        }
    return;
}

// Eight ordered row streams per column, then a fixed binary tree.
template<narrow T>
__global__ void column_sum(const T* a,T* y,size_t n,size_t period,size_t rows) {
    __shared__ float partial[8][32];
    int k=threadIdx.x/32,j=threadIdx.x%32;
    for (size_t col=size_t(blockIdx.x)*32;col<period;col+=gridDim.x*32) {
        size_t i=col+j;
        float v=0;
        if (i<period) {
            if (n==1) v=k ? 0.f : float(a[0]);
            else for (size_t r=k;r<rows;r+=8) v+=float(a[r*period+i]);
        }
        __syncthreads();
        partial[k][j]=v;
        __syncthreads();
        if (!k && i<period) {
            float s[4];
#pragma unroll
            for (int h=0;h<4;++h) s[h]=partial[h][j]+partial[h+4][j];
            y[i]=cast<T>((s[0]+s[2])+(s[1]+s[3]));
        }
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
    if (!z.rank) {
        column_sum<<<grid((d+31)/32),256,0,ctx.stream>>>(x.template as<T>(),y.template as<T>(),n,d,n/d);
    } else {
        auto run=[&]<int V>() {
            dim3 dims(grid((d-1)/(256*V)+1),grid(n/d));
            add<T,V><<<dims,256,0,ctx.stream>>>(x.template as<T>(),z.template as<T>(),y.template as<T>(),n/d,d);
            return;
        };
        if (!(d%8) && !((uintptr_t(x.ptr)|uintptr_t(z.ptr)|uintptr_t(y.ptr))&15))
            run.template operator()<8>();
        else run.template operator()<1>();
    }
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
