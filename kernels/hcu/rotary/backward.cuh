// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../ops_bwd/common.cuh"

namespace hk_ops::backward {
namespace impl {
// floor(2^32 / d) underestimates the quotient by at most one.
// The explicit d=1 case avoids representing 2^32 as a 32-bit multiplier.
struct divisor {
    unsigned d, magic;
    explicit divisor(unsigned n) : d(n), magic(n>1 ? unsigned((1ULL<<32)/n) : 0) {}
    template<class I>
    __device__ I divide(I i) const {
        if constexpr (sizeof(I)>4) return i/d;
        if (d==1) return i;
        unsigned q=unsigned((uint64_t(i)*magic)>>32);
        return q+unsigned(i-q*d>=d);
    }
};

template<class T, class I, int P, int NT>
__global__ __launch_bounds__(NT) void rotate(const T* dy, const T* cs, const T* sn, T* dx,
                                             unsigned rows, unsigned d, divisor half,
                                             divisor sequence, divisor tail) {
    I i=(I(blockIdx.x)*NT+threadIdx.x)*P;
    unsigned h=half.d;
    if (i>=I(rows)*(d-h)) return;
    if (i>=I(rows)*h) {
        I k=i-I(rows)*h;
        k+=(tail.divide(k)+1)*2*h;
        packet<T,P> copy;
        copy.read(dy+k);
        copy.write(dx+k);
        return;
    }
    I row=half.divide(i);
    I j=i+row*(d-h), pos=i-sequence.divide(row)*sequence.d*h;
    packet<T,P> a,b,c,s;
    a.read(dy+j); b.read(dy+j+h); c.read(cs+pos); s.read(sn+pos);
    float l[P],r[P];
#pragma unroll
    for (int k=0; k<P; ++k) {
        l[k]=a.get(k)*c.get(k)+b.get(k)*s.get(k);
        r[k]=b.get(k)*c.get(k)-a.get(k)*s.get(k);
    }
    store(dx+j,l);
    store(dx+j+h,r);
    return;
}
} // namespace impl

template<impl::activation T>
inline void rotary(tensor<T> dout, tensor<T> cos, tensor<T> sin, tensor<T> dx,
                   hipStream_t stream=nullptr) {
    using impl::require;
    require(dout.rank()==4 && dout.matches(dx),"expected matching [B,H,N,D]");
    int d=dout.cols(), h=cos.cols(), n=dout.dim(2), rows=dout.rows();
    require(d%16==0 && d<=256,"invalid rotary width");
    require(cos.rank()==2 && cos.matches(sin) && cos.rows()>=n && h<=d/2,"invalid rotary tables");
    bool aligned=detail::validate<T>(stream,{dout,cos,sin},{dx});
    auto launch=[&]<class I,int P,int NT>() {
        size_t blocks=(size_t(rows)*(d-h)+P*NT-1)/(P*NT);
        require(blocks<=INT_MAX,"rotary grid too large");
        impl::rotate<T,I,P,NT><<<unsigned(blocks),NT,0,stream>>>(dout.data(),cos.data(),sin.data(),
            dx.data(),rows,d,impl::divisor(h),impl::divisor(n),impl::divisor(std::max(1,d-2*h)));
        return;
    };
#ifdef KITTENS_GFX936
    constexpr int nt=64;
#else
    constexpr int nt=256;
#endif
    if (size_t(rows)*d<=INT_MAX) {
        if (aligned && h%8==0) launch.template operator()<unsigned,8,nt>();
        else launch.template operator()<unsigned,1,256>();
    } else launch.template operator()<size_t,1,256>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_ops::backward
