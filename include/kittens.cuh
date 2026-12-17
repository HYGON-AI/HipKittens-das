// SPDX-License-Identifier: MIT
// Copyright (c) 2024 HazyResearch
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon in 2026: adapted for Hygon HCU (gfx936/gfx938).

#pragma once
#if !defined(KITTENS_HCU)
#error "Select GPU_TARGET=HCU HCU_ARCH=gfx936 or gfx938"
#endif
#include "hcu/includes.cuh"
