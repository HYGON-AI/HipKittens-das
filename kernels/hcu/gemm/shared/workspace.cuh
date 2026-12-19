// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <atomic>

namespace hk_gemm::detail {
using namespace kittens;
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
static_assert(std::is_trivially_destructible_v<Slot>);

template<Slot (&split_pool)[16][4]>
class PoolLease {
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
    PoolLease(const PoolLease&) = delete;
    PoolLease& operator=(const PoolLease&) = delete;
    ~PoolLease() noexcept { (void)close(); }
    arch::f32x4* data() const { return ptr; }
    void release() { HK_CHECK(close()); return; }

    PoolLease(hipStream_t stream, int partials) : st(stream) {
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
} // namespace hk_gemm::detail
