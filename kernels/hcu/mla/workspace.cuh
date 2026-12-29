// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "kittens.cuh"
#include <atomic>

namespace hk_mla::detail {
using namespace kittens;
constexpr size_t slot_bytes = 16*1024*1024;

struct split_slot {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    float* mem = nullptr;
    hipEvent_t done = nullptr;
    uint64_t owner = 0, stream_id = 0;
    bool retired = false;

    hipError_t initialize(hipStream_t st) {
        hipEvent_t ev = nullptr;
        void* ptr = nullptr;
        auto rc = hipEventCreateWithFlags(&ev,hipEventDisableTiming);
        if (rc!=hipSuccess) return rc;
        rc = hipMallocAsync(&ptr,slot_bytes,st);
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
        mem = static_cast<float*>(ptr);
        return hipSuccess;
    }
};

// No HIP calls from static destructors. Only the host enqueue interval is
// locked. An event orders GPU accesses when ownership changes streams.
static_assert(std::is_trivially_destructible_v<split_slot>);

inline split_slot split_pool[16][4];
class split_lease {
    hipStream_t st;
    split_slot* slot = nullptr;
    float* ptr = nullptr;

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
    split_lease(const split_lease&) = delete;
    split_lease& operator=(const split_lease&) = delete;
    ~split_lease() noexcept { (void)close(); }
    float* data() const { return ptr; }
    void release() { HK_CHECK(close()); return; }

    split_lease(hipStream_t stream, size_t bytes) : st(stream) {
        int dev;
        HK_CHECK(hipGetDevice(&dev));
        if (bytes<=slot_bytes && dev>=0 && dev<16) {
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
        HK_CHECK(hipMallocAsync(&tmp,bytes,st));
        ptr = static_cast<float*>(tmp);
    }
};
} // namespace hk_mla::detail
