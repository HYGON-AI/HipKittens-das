// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "masked.cuh"
#include <algorithm>
#include <atomic>
#include <climits>

namespace hk_gemm {
using namespace kittens;
static_assert(4*sizeof(stage_t<bf16>)==16384);
static_assert(sizeof(stage_t<half>)==sizeof(stage_t<bf16>));

inline void validate(int64_t m, int64_t n, int64_t k) {
    if (m<=0 || n<=0 || k<=0)
        throw std::invalid_argument("positive M, N and K required");
    if (m>INT_MAX || n>INT_MAX || k>INT_MAX || tile_count(m,64)*tile_count(n,64)>INT_MAX)
        throw std::invalid_argument("GEMM exceeds index or grid limits");
    return;
}

template<bool VectorA, bool VectorB, class Consume, class T>
__device__ inline void pipeline(mat<T> a, mat<T> bt, int bm, int bn, stage_t<T> (&as)[2], Consume consume) {
    __shared__ stage_t<T> bs[2];
    G::transfer<64,32,VectorA,T> next_a;
    G::transfer<64,32,VectorB,T> next_b;
    const int tiles = a.cols()/32;
    // DTK can sink scalar loads past MMACs or issue a consuming LDS write
    // too early. On gfx936 this also affects both mixed-alignment variants.
#ifdef KITTENS_GFX936
    constexpr bool guard_schedule = !VectorA || !VectorB;
#else
    constexpr bool guard_schedule = !VectorA && !VectorB;
#endif
    next_a.prefetch(a,{0,0,bm*64,0});
    next_b.prefetch(bt,{0,0,bn*64,0});
    next_a.commit(as[0]);
    next_b.commit(bs[0]);
    G::sync(); // Publish both operands of tile 0 to all four waves.

    int cur = 0;
    for (int t=0; t<tiles-1; ++t) {
        const int col = (t+1)*32;
        next_a.prefetch(a,{0,0,bm*64,col});
        next_b.prefetch(bt,{0,0,bn*64,col});
        if constexpr (guard_schedule) arch::schedule_boundary();
        rt<T,32,32> x, y;
        load(x,subtile_inplace<32,32>(as[cur],{warpid()/2,0}));
        load(y,subtile_inplace<32,32>(bs[cur],{warpid()%2,0}));
        consume(t,x,y);
        if constexpr (guard_schedule) arch::schedule_boundary();
        // The other slot is unused at t=0. Thereafter the preceding
        // barrier retired every wave's reads of that slot (tile t-1).
        cur ^= 1;
        next_a.commit(as[cur]);
        next_b.commit(bs[cur]);
        G::sync(); // Publish t+1 and retire all reads of t before slot reuse.
    }

    // Includes K=32. No speculative next tile and no further LDS writes.
    rt<T,32,32> x, y;
    load(x,subtile_inplace<32,32>(as[cur],{warpid()/2,0}));
    load(y,subtile_inplace<32,32>(bs[cur],{warpid()%2,0}));
    consume(tiles-1,x,y);
    return;
}

template<bool VectorA, bool VectorB, bool PackOut=false, class T>
__global__ void gemm(mat<T> a, mat<T> bt, mat<T> out) {
    __shared__ stage_t<T> as[2];
    const int blocks_n = out.cols()/64;
    const int bm = blockIdx.x/blocks_n, bn = blockIdx.x%blocks_n;
#ifdef KITTENS_GFX936
    // Convert once after the epilogue, keeping native slots across all K tiles.
    rt_fl<32,32,kittens::detail::mmac_native_l> acc;
    zero(acc);
    pipeline<VectorA,VectorB>(a,bt,bm,bn,as,[&](int, auto& x, auto& y) {
        kittens::detail::mma_accumulate(acc,x,y,acc);
        return;
    });
    arch::schedule_boundary(); // Finish the last MMACs before the first lane exchange.
    rt_fl<32,32,col_l> dst;
    kittens::detail::convert_layout(dst,acc);
    if constexpr (PackOut) detail::lds_pk(out,dst,{2*bm+warpid()/2,2*bn+warpid()%2},as);
    else store(out,dst,{2*bm+warpid()/2,2*bn+warpid()%2});
#else
    rt_fl<32,32,col_l> acc;
    zero(acc);
    pipeline<VectorA,VectorB>(a,bt,bm,bn,as,[&](int, auto& x, auto& y) {
        mma_ABt(acc,x,y,acc);
        return;
    });
    if constexpr (PackOut && std::is_same_v<T,half>)
        detail::lds_pk(out,acc,{2*bm+warpid()/2,2*bn+warpid()%2},as);
    else if constexpr (PackOut) detail::direct_pk(out,acc,{2*bm+warpid()/2,2*bn+warpid()%2});
    else store(out,acc,{2*bm+warpid()/2,2*bn+warpid()%2});
#endif
    return;
}

template<class T> inline bool overlaps(mat<T> a, mat<T> b) {
    auto x=reinterpret_cast<uintptr_t>(a.raw_ptr);
    auto y=reinterpret_cast<uintptr_t>(b.raw_ptr);
    return x<y ? y-x<size_t(a.rows())*a.cols()*sizeof(T)
               : x-y<size_t(b.rows())*b.cols()*sizeof(T);
}

namespace detail {
constexpr int max_partials = 256;
constexpr size_t partial_bytes = 64*64*sizeof(float);

struct Slot {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    arch::f32x4* mem = nullptr;
    hipEvent_t done = nullptr;
    uint64_t owner = 0, stream_id = 0;
    bool retired = false;

    hipError_t initialize(hipStream_t st) {
        hipEvent_t ev = nullptr;
        void* ptr = nullptr;
        auto rc = hipEventCreateWithFlags(&ev,hipEventDisableTiming);
        if (rc!=hipSuccess) return rc;
        rc = hipMallocAsync(&ptr,max_partials*partial_bytes,st);
        if (rc==hipSuccess) {
            rc = hipEventRecord(ev,st);
            if (rc!=hipSuccess) (void)hipFreeAsync(ptr,st);
        }
        if (rc!=hipSuccess) {
            (void)hipEventDestroy(ev);
            return rc;
        }
        // Publish only a complete pair with an event covering allocation.
        done = ev;
        mem = static_cast<arch::f32x4*>(ptr);
        return hipSuccess;
    }
};

// No HIP calls from static destructors. Only the host enqueue interval is
// locked. An event orders GPU accesses when ownership changes streams.
inline Slot split_pool[16][4];
static_assert(std::is_trivially_destructible_v<Slot>);

class Lease {
    hipStream_t st;
    Slot* slot = nullptr;
    arch::f32x4* ptr = nullptr;

    hipError_t close() noexcept {
        hipError_t rc = hipSuccess;
        if (slot) {
            rc = hipEventRecord(slot->done,st);
            // An older event cannot protect this launch if recording failed.
            slot->retired = rc!=hipSuccess;
            slot->busy.clear(std::memory_order_release);
            slot = nullptr;
        } else if (ptr) {
            rc = hipFreeAsync(ptr,st);
        }
        ptr = nullptr;
        return rc;
    }

public:
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() noexcept { (void)close(); }
    arch::f32x4* data() const { return ptr; }
    void release() { HK_CHECK(close()); return; }

    Lease(hipStream_t stream, int partials) : st(stream) {
        int dev;
        HK_CHECK(hipGetDevice(&dev));
        if (dev>=0 && dev<16) {
            unsigned long long raw = 0;
            uint64_t tag = 1;
            if (st) {
                if (hipStreamGetId(st,&raw)==hipSuccess) tag = (uint64_t(raw)<<1) | 2ULL;
                else tag = 0;
            }
            // Prefer same-stream reuse, then a free slot, then a device wait.
            for (int pass=tag ? 0 : 1; pass<3; ++pass) {
                for (auto& s : split_pool[dev]) {
                    if (s.busy.test_and_set(std::memory_order_acquire)) continue;
                    // The tag reserves two values and can alias consecutive IDs.
                    const bool same = tag && s.owner==tag && s.stream_id==raw;
                    if (s.retired || (pass==0 && !same)) {
                        s.busy.clear(std::memory_order_release);
                        continue;
                    }
                    hipError_t rc = hipSuccess;
                    const bool query = s.mem && !same && pass==1;
                    if (!s.mem) rc = s.initialize(st);
                    else if (!same) rc = pass==1 ? hipEventQuery(s.done)
                                                 : hipStreamWaitEvent(st,s.done,0);
                    if (rc!=hipSuccess) {
                        s.busy.clear(std::memory_order_release);
                        if (query && rc==hipErrorNotReady) continue;
                        HK_CHECK(rc);
                    }
                    s.owner = tag;
                    s.stream_id = raw;
                    slot = &s;
                    ptr = s.mem;
                    return;
                }
            }
        }
        // All slots host-locked or outside the cache. Never spin on a host lock.
        void* tmp = nullptr;
        HK_CHECK(hipMallocAsync(&tmp,partials*partial_bytes,st));
        ptr = static_cast<arch::f32x4*>(tmp);
    }
};
} // namespace detail

} // namespace hk_gemm
