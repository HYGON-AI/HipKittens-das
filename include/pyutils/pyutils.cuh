// SPDX-License-Identifier: MIT
// Copyright (c) 2024 HazyResearch
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon in 2026: adapted for Hygon HCU (gfx936/gfx938).

#pragma once
#include "kittens.cuh"
#include <pybind11/pybind11.h>
#include <string_view>

namespace kittens::py {
namespace pyb = pybind11;

// Save and restore the calling thread's HIP device, also on Python exceptions.
class scoped_device {
    int previous;
    bool changed;
public:
    explicit scoped_device(int requested) {
        HK_CHECK(hipGetDevice(&previous));
        changed = previous != requested;
        if (changed) HK_CHECK(hipSetDevice(requested));
    }
    scoped_device(const scoped_device&) = delete;
    scoped_device& operator=(const scoped_device&) = delete;
    ~scoped_device() { if (changed) (void)hipSetDevice(previous); }
    void restore() {
        if (changed) HK_CHECK(hipSetDevice(previous));
        changed = false;
        return;
    }
};

struct tensor_info {
    int device;
    int64_t rows, cols;
};

inline tensor_info check_matrix(const pyb::object& torch, const pyb::object& x, const char* name,
                                pyb::object& dtype) {
    auto fail = [name](const char* message) { throw pyb::value_error(std::string(name)+message); };
    if (!pyb::isinstance(x,torch.attr("Tensor"))) fail(" must be a tensor");
    if (!x.attr("is_cuda").cast<bool>()) fail(" must be on GPU");
    if (!dtype) {
        dtype = x.attr("dtype");
        if (dtype.ptr()!=torch.attr("bfloat16").ptr() && dtype.ptr()!=torch.attr("float16").ptr())
            fail(" must be bfloat16 or float16");
    } else if (x.attr("dtype").ptr()!=dtype.ptr()) {
        throw pyb::value_error(std::string(name)+" must match A dtype "+pyb::str(dtype).cast<std::string>());
    }
    const pyb::tuple shape = x.attr("shape");
    if (shape.size()!=2) fail(" must have rank 2");
    if (!x.attr("is_contiguous")().cast<bool>()) fail(" must be contiguous");
    return {x.attr("device").attr("index").cast<int>(),shape[0].cast<int64_t>(),shape[1].cast<int64_t>()};
}

inline hipStream_t current_stream(const pyb::object& torch, const pyb::object& a) {
    auto stream = torch.attr("cuda").attr("current_stream")(a.attr("device"));
    return reinterpret_cast<hipStream_t>(stream.attr("cuda_stream").cast<uintptr_t>());
}
} // namespace kittens::py
