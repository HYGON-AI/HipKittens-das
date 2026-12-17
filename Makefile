# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

.DEFAULT_GOAL := all
include make/hcu.mk
.PHONY: all headers unit standalone python check upstream
all: headers unit standalone
headers: $(OUT)/headers.o
	HIPCXX=$(HIPCXX) bash tests/unit/hcu/headers.sh $(OUT) $(FLAGS)
$(OUT)/headers.o: tests/unit/hcu/headers.cpp $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -c $< -o $@
unit: $(OUT)/wave
standalone: $(OUT)/gemm
$(OUT)/wave: tests/unit/hcu/wave.cpp
$(OUT)/gemm: $(KERNEL)/standalone.cpp $(KERNEL)/kernel.cuh
$(OUT)/wave $(OUT)/gemm: $(CONFIG) $(HEADERS) tests/common/test.hpp
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $(filter %.cpp,$^) -o $@
python: $(OUT)/tk_kernel.so
$(OUT)/tk_kernel.so: $(KERNEL)/binding.cpp $(KERNEL)/kernel.cuh $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
check: all python
	$(OUT)/wave
	$(OUT)/gemm
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py
upstream: python
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py --upstream
# headers.o lists all headers explicitly. Its depfile is for the dependency audit.
-include $(OUT)/wave.d $(OUT)/gemm.d $(OUT)/tk_kernel.so.d
