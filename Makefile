# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

.DEFAULT_GOAL := all
include make/hcu.mk
FP16 := kernels/hcu/gemm/fp16fp32
GEMM_HEADERS := $(wildcard kernels/hcu/gemm/*/*.cuh)
.PHONY: all headers unit standalone python check upstream upstream-fp16
all: headers unit standalone
headers: $(OUT)/headers.o
	HIPCXX=$(HIPCXX) bash tests/unit/hcu/headers.sh $(OUT) $(FLAGS)
$(OUT)/headers.o: tests/unit/hcu/headers.cpp $(CONFIG) $(HEADERS) $(GEMM_HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -c $< -o $@
unit: $(OUT)/wave
standalone: $(OUT)/gemm $(OUT)/gemm_fp16
$(OUT)/wave: tests/unit/hcu/wave.cpp
$(OUT)/gemm: $(KERNEL)/standalone.cpp $(KERNEL)/kernel.cuh
$(OUT)/gemm_fp16: $(FP16)/standalone.cpp $(FP16)/kernel.cuh
$(OUT)/gemm $(OUT)/gemm_fp16: $(GEMM_HEADERS)
$(OUT)/wave $(OUT)/gemm $(OUT)/gemm_fp16: $(CONFIG) $(HEADERS) tests/common/test.hpp
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $(filter %.cpp,$^) -o $@
python: $(OUT)/tk_kernel.so
$(OUT)/tk_kernel.so: $(KERNEL)/binding.cpp $(GEMM_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
check: all python
	$(OUT)/wave
	$(OUT)/gemm
	$(OUT)/gemm_fp16
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(FP16)/test.py
upstream: python
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py --upstream
upstream-fp16: python
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(FP16)/test.py --upstream
# headers.o lists all headers explicitly. Its depfile is for the dependency audit.
-include $(OUT)/wave.d $(OUT)/gemm.d $(OUT)/gemm_fp16.d $(OUT)/tk_kernel.so.d
