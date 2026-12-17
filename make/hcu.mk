# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

GPU_TARGET ?= HCU
DTK_ROOT ?= /opt/dtk
HIPCXX ?= $(DTK_ROOT)/bin/hipcc
PYTHON ?= python3
ifneq ($(GPU_TARGET),HCU)
$(error Only GPU_TARGET=HCU is supported)
endif
ifeq ($(HCU_ARCH),gfx936)
ARCH_DEFINE := KITTENS_GFX936
else ifeq ($(HCU_ARCH),gfx938)
ARCH_DEFINE := KITTENS_GFX938
else
$(error Set HCU_ARCH=gfx936 or gfx938 explicitly. Other architectures are not enabled)
endif
export HCU_ARCH
OUT := build/$(HCU_ARCH)
KERNEL := kernels/hcu/gemm/bf16fp32
FLAGS := -x hip -std=c++20 -O3 -Wall -Wextra -Iinclude -I. -DKITTENS_HCU -D$(ARCH_DEFINE) --offload-arch=$(HCU_ARCH) $(EXTRA_FLAGS)
# Also track header changes when the compiler emits only host dependencies.
HEADERS := $(shell find include -name '*.cuh')
CONFIG := $(OUT)/config
PYCONFIG := $(OUT)/pyconfig
.PHONY: FORCE
# Preserve timestamps on no-op checks. Only the extension needs Python.
update_config = if cmp -s $@.new $@; then rm -f $@.new; else mv $@.new $@; fi
$(CONFIG): FORCE
	@mkdir -p $(@D)
	@{ echo '$(HIPCXX) $(FLAGS)'; $(HIPCXX) --version | sed -E 's/\(http.*//'; } > $@.new
	@$(update_config)

$(PYCONFIG): FORCE
	@mkdir -p $(@D)
	@set -e; { echo '$(PYTHON)'; \
	    $(PYTHON) -c 'import sys,sysconfig,pybind11; print(sys.executable,sys.version,sysconfig.get_config_var("SOABI"),pybind11.__version__)'; \
	    $(PYTHON) -m pybind11 --includes; } > $@.new
	@$(update_config)
