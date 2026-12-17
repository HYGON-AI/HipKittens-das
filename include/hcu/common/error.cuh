// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace kittens {
inline void check_hip(hipError_t status, const char* call, const char* file, int line) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + call +
                                 " failed: " + hipGetErrorString(status));
}
} // namespace kittens
#define HK_CHECK(call) ::kittens::check_hip((call), #call, __FILE__, __LINE__)
