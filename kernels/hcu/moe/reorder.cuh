// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "common.cuh"

namespace hk_moe::detail {
// A wave scans routing slots in order. Popcount of lower lanes gives a
// stable local rank. The count of valid smaller IDs gives the base offset.
// The output map itself holds local ranks until the next kernel.
template<int Waves=2>
__global__ __launch_bounds__(64*Waves)
void rank_rows(const int* ids,int* offsets,int* map,int e,int rows) {
    int l=laneid();
    for (int64_t expert=blockIdx.x*Waves+warpid();expert<e;expert+=gridDim.x*Waves) {
        int lower=0,rank=0;
        for (int64_t base=0;base<rows;base+=64) {
            int64_t i=base+l;
            int id=i<rows ? ids[i] : -1;
            auto match=__ballot(id==expert);
            lower+=__popcll(__ballot(unsigned(id)<unsigned(expert)));
            if (id==expert) map[i]=rank+__popcll(match&((1ull<<l)-1));
            rank+=__popcll(match);
        }
        if (l==0) {
            offsets[expert]=lower;
            if (expert==e-1) offsets[e]=lower+rank;
        }
    }
    return;
}

// Each wave owns a contiguous interval. After counting, wave zero scans
// experts in order and replaces each subtotal with an absolute row base.
template<int Waves,int Groups,bool Registers>
__global__ __launch_bounds__(64*Waves)
void histogram(const int* ids,int* offsets,int* map,int e,int rows) {
    constexpr int pitch=Groups*64+1;
    __shared__ int counts[Waves][pitch];
    int wave=warpid(),l=laneid();
    int64_t begin=int64_t(rows)*wave/Waves,end=int64_t(rows)*(wave+1)/Waves;
    auto scan=[&]<bool Emit>() {
        int subtotal[Groups]{};
        if constexpr (Registers) {
            if constexpr (Emit) {
#pragma unroll
                for (int g=0;g<Groups;++g) subtotal[g]=counts[wave][g*64+l];
            }
        } else if constexpr (!Emit) {
            for (int j=l;j<e;j+=64) counts[wave][j]=0;
            __builtin_amdgcn_wave_barrier();
        }
        for (int64_t base=begin;base<end;base+=64) {
            int64_t i=base+l;
            int id=i<end ? ids[i] : -1;
            auto active=__ballot(unsigned(id)<unsigned(e));
            int dst=-1;
            if constexpr (Registers) {
                // A lane owns the experts with its low six ID bits. Ballots
                // count all peer sets at once without indirect LDS accesses.
                auto own=active,peers=active;
#pragma unroll
                for (int bit=1;bit<64;bit*=2) {
                    auto high=__ballot(id&bit);
                    own&=(l&bit) ? high : ~high;
                    if constexpr (Emit) peers&=(id&bit) ? high : ~high;
                }
                int offset=0;
#pragma unroll
                for (int g=0;g<Groups;++g) {
                    auto group=Groups==1 ? active : active&__ballot(unsigned(id)/64==unsigned(g));
                    if constexpr (Emit) {
                        // Each gather stays in one 32-lane bank set. A direct
                        // gather from IDs i and i+32 can conflict on the crossbar.
                        int lo=__shfl(subtotal[g],id&31,64);
                        int hi=__shfl(subtotal[g],32+(id&31),64);
                        asm volatile("" : "+v"(lo), "+v"(hi));
                        int n=(id&32) ? hi : lo;
                        if (unsigned(id)/64==unsigned(g)) {
                            offset=n;
                            peers&=group;
                        }
                    }
                    subtotal[g]+=__popcll(own&group);
                }
                if constexpr (Emit) {
                    if (unsigned(id)<unsigned(e)) dst=offset+__popcll(peers&((1ull<<l)-1));
                }
            } else {
                // Peel one equivalence class at a time. Exactly one active
                // lane may address a data-dependent LDS bin.
                while (active) {
                    int src=__ffsll(active)-1;
                    int target=__shfl(id,src,64);
                    auto peers=active&__ballot(id==target);
                    int offset=0;
                    if (l==src) {
                        offset=counts[wave][target];
                        counts[wave][target]=offset+__popcll(peers);
                    }
                    if constexpr (Emit) {
                        offset=__shfl(offset,src,64);
                        if (id==target) dst=offset+__popcll(peers&((1ull<<l)-1));
                    }
                    active&=~peers;
                }
                __builtin_amdgcn_wave_barrier();
            }
            if constexpr (Emit) if (i<end) map[i]=dst;
        }
        if constexpr (Registers && !Emit) {
#pragma unroll
            for (int g=0;g<Groups;++g) counts[wave][g*64+l]=subtotal[g];
        }
        return;
    };
    scan.template operator()<false>();
    __syncthreads();
    if (!wave) {
        int carry=0;
        for (int base=0;base<e;base+=64) {
            int j=base+l,total=0,prior[Waves];
#pragma unroll
            for (int a=0;a<Waves;++a) {
                prior[a]=total;
                if (j<e) total+=counts[a][j];
            }
            int sum=total;
#pragma unroll
            for (int step=1;step<64;step*=2) {
                int n=__shfl_up(sum,step,64);
                if (l>=step) sum+=n;
            }
            int start=carry+(sum-total);
            carry+=__shfl(sum,63,64);
            if (j<e) {
                offsets[j]=start;
#pragma unroll
                for (int a=0;a<Waves;++a) counts[a][j]=start+prior[a];
            }
        }
        if (!l) offsets[e]=carry;
    }
    __syncthreads();
    scan.template operator()<true>();
    return;
}

// Only lane zero reads a temporary rank. Its broadcast happens before
// replacing that rank with the absolute destination row.
using packet=unsigned __attribute__((ext_vector_type(4)));
template<int Waves=2>
__global__ __launch_bounds__(64*Waves)
void scatter(const unsigned char* x,const int* ids,const int* offsets,int* map,
             unsigned char* y,int e,int k,int rows,size_t bytes) {
    int l=laneid();
    for (int64_t i=blockIdx.x*Waves+warpid();i<rows;i+=gridDim.x*Waves) {
        int dst;
        if (ids) {
            int id=ids[i];
            if (unsigned(id)>=unsigned(e)) {
                if (!l) map[i]=-1;
                continue;
            }
            int r=l==0 ? map[i] : 0;
            dst=__shfl(r,0,64)+offsets[id];
            if (!l) map[i]=dst;
        } else {
            dst=map[i];
            if (dst<0) continue;
        }
        auto src=x+(i/k)*bytes;
        auto out=y+size_t(dst)*bytes;
        if (!((uintptr_t(src)|uintptr_t(out)|bytes)&15)) {
            for (size_t j=16*l;j<bytes;j+=1024) {
                packet v;
                __builtin_memcpy(&v,__builtin_assume_aligned(src+j,16),16);
                __builtin_memcpy(__builtin_assume_aligned(out+j,16),&v,16);
            }
        } else {
            for (size_t j=l;j<bytes;j+=64) out[j]=src[j];
        }
    }
    return;
}

template<class T,bool Vector>
__global__ __launch_bounds__(256)
void merge(const T* x,const int* map,const float* weights,T* out,int m,int k,int d,size_t size) {
    constexpr int width=Vector ? 8 : 1;
    for (size_t i=blockIdx.x*256+threadIdx.x;i<size;i+=gridDim.x*256) {
        size_t row=i/(d/width),col=i*width-row*d;
        float acc[width]{};
        for (int j=0;j<k;++j) {
            int src=map[row*k+j];
            if (unsigned(src)>=unsigned(m)) continue;
            float w=weights[row*k+j];
            auto ptr=x+size_t(src)*d+col;
            T v[width];
            if constexpr (Vector) __builtin_memcpy(v,__builtin_assume_aligned(ptr,16),16);
            else v[0]=*ptr;
#pragma unroll
            for (int u=0;u<width;++u) acc[u]=__builtin_fmaf(float(v[u]),w,acc[u]);
        }
        T a[width];
#pragma unroll
        for (int u=0;u<width;++u) a[u]=cast<T>(acc[u]);
        if constexpr (Vector) __builtin_memcpy(__builtin_assume_aligned(out+i*width,16),a,16);
        else out[i]=a[0];
    }
    return;
}
template<payload T>
inline void launch_permute(view<T> hidden,view<int> ids,view<T> permuted,view<int> offsets,
                    view<int> map,launch_context ctx) {
    auto st=ctx.stream;
    auto x=hidden.get(),i=ids.get(),y=permuted.get(),o=offsets.get(),r=map.get();
    int t=x.d[0],d=x.d[1],k=i.d[1],e=o.d[0]-1;
    detail::require(x.rank==2 && i.matches({t,k}) && r.matches({t,k}) && o.rank==1 && e>0 &&
                    y.rank==2 && y.d[1]==d && int64_t(t)*k<=y.d[0],"expected [T,D], ids/map[T,K], [M>=T*K,D], offsets[E+1]");
    ctx.validate({x,i},{y,o,r});
    auto src=static_cast<int*>(i.ptr),dst=static_cast<int*>(r.ptr),prefix=static_cast<int*>(o.ptr);
    if (e<=512) {
        auto run=[&]<int G>() {
            histogram<16,G,true><<<1,1024,0,st>>>(src,prefix,dst,e,t*k);
        };
        if (t*k<=8) histogram<1,8,false><<<1,64,0,st>>>(src,prefix,dst,e,t*k);
        else if (e<=64) run.template operator()<1>();
        else if (e<=256) run.template operator()<4>();
        else run.template operator()<8>();
        src=nullptr;
    } else rank_rows<><<<grid((e+1)/2),128,0,st>>>(src,prefix,dst,e,t*k);
    HK_CHECK(hipGetLastError());
    detail::scatter<><<<detail::grid((size_t(t)*k+1)/2),128,0,st>>>(
        static_cast<const unsigned char*>(x.ptr),src,prefix,dst,static_cast<unsigned char*>(y.ptr),
        e,k,t*k,size_t(d)*sizeof(T));
    HK_CHECK(hipGetLastError());
    return;
}

template<detail::narrow T>
inline void launch_unpermute(view<T> experts,view<int> map,view<float> weights,view<T> out,launch_context ctx) {
    auto st=ctx.stream;
    auto x=experts.get(),r=map.get(),w=weights.get(),y=out.get();
    int t=y.d[0],d=y.d[1],k=r.d[1];
    detail::require(x.rank==2 && x.d[1]==d && y.rank==2 && r.matches({t,k}) && w.matches({t,k}),
                    "expected [M,D], map/weights[T,K], [T,D]");
    ctx.validate({x,r,w},{y});
    auto run=[&]<bool V>() {
        size_t count=size_t(t)*d/(V ? 8 : 1);
        detail::merge<T,V><<<detail::grid((count+255)/256),256,0,st>>>(static_cast<T*>(x.ptr),
            static_cast<int*>(r.ptr),static_cast<float*>(w.ptr),static_cast<T*>(y.ptr),x.d[0],k,d,count);
    };
    if (!((uintptr_t(x.ptr)|uintptr_t(y.ptr)|size_t(d)*2)&15)) run.template operator()<true>();
    else run.template operator()<false>();
    HK_CHECK(hipGetLastError());
    return;
}
} // namespace hk_moe::detail

namespace hk_moe {
template<detail::payload T>
inline void permute(view<T> hidden,view<int> ids,view<T> permuted,view<int> offsets,
                    view<int> map,hipStream_t st=nullptr) {
    detail::launch_permute(hidden,ids,permuted,offsets,map,{st});
    return;
}

template<detail::narrow T>
inline void unpermute(view<T> experts,view<int> map,view<float> weights,view<T> out,hipStream_t st=nullptr) {
    detail::launch_unpermute(experts,map,weights,out,{st});
    return;
}
} // namespace hk_moe
