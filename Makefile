# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

.DEFAULT_GOAL := all
include make/hcu.mk
TRAIN := kernels/hcu/train
TRAIN_HEADERS := $(wildcard $(TRAIN)/*.cuh)
standalone: $(OUT)/train
python: $(OUT)/tk_train.so
$(OUT)/train: $(TRAIN)/standalone.cpp tests/common/test.hpp $(TRAIN_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_train.so: $(TRAIN)/binding.cpp $(TRAIN_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/train.d $(OUT)/tk_train.so.d

MOE := kernels/hcu/moe
MOE_HEADERS := $(wildcard $(MOE)/*.cuh)
standalone: $(OUT)/moe
python: $(OUT)/tk_moe.so
$(OUT)/moe: $(MOE)/standalone.cpp tests/common/test.hpp $(MOE_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_moe.so: $(MOE)/binding.cpp $(MOE_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/moe.d $(OUT)/tk_moe.so.d

MLA := kernels/hcu/mla
MLA_HEADERS := $(wildcard $(MLA)/*.cuh)
standalone: $(OUT)/attn_mla
python: $(OUT)/tk_mla.so
$(OUT)/attn_mla: $(MLA)/standalone.cpp tests/common/test.hpp $(MLA_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_mla.so: $(MLA)/binding.cpp $(MLA_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/attn_mla.d $(OUT)/tk_mla.so.d

INT8 := kernels/hcu/gemm/int8fp32
INT8_HEADERS := $(wildcard $(INT8)/*.cuh) $(wildcard kernels/hcu/gemm/shared/*.cuh)
standalone: $(OUT)/gemm_int8
python: $(OUT)/tk_int8.so
$(OUT)/gemm_int8: $(INT8)/standalone.cpp tests/common/test.hpp $(INT8_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_int8.so: $(INT8)/binding.cpp $(INT8_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/gemm_int8.d $(OUT)/tk_int8.so.d

FP16 := kernels/hcu/gemm/fp16fp32
OPS := kernels/hcu/ops
BWD := kernels/hcu/ops_bwd
BWD_HEADERS := $(wildcard $(BWD)/*.cuh) $(addprefix kernels/hcu/attn/,varlen.cuh bwd_core.cuh backward.cuh) $(addprefix kernels/hcu/,rotary/backward.cuh softmax/backward.cuh layernorm/backward.cuh ops/tensor.cuh ops/rows.cuh softmax/kernel.cuh)
standalone: $(OUT)/ops_bwd
python: $(OUT)/tk_ops_bwd.so
$(OUT)/ops_bwd: $(BWD)/standalone.cpp tests/common/test.hpp $(BWD_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_ops_bwd.so: $(BWD)/binding.cpp $(BWD_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/ops_bwd.d $(OUT)/tk_ops_bwd.so.d
OPS_HEADERS := $(wildcard $(OPS)/*.cuh) $(addprefix kernels/hcu/,rotary/kernel.cuh softmax/kernel.cuh layernorm/kernel.cuh attn/varlen.cuh attn/long.cuh attn/kernel.cuh attn/paged.cuh attn/decode.cuh attn/fp8.cuh attn/fp8_core.cuh attn/fp8_prefill.cuh attn/fp8_stream.cuh gemm/shared/workspace.cuh)
GEMM_HEADERS := $(wildcard kernels/hcu/gemm/shared/*.cuh $(KERNEL)/*.cuh $(FP16)/*.cuh)
EPI := kernels/hcu/gemm/epilogue
EPI_HEADERS := $(wildcard $(EPI)/*.cuh) $(OPS)/tensor.cuh $(GEMM_HEADERS)
standalone: $(OUT)/gemm_epilogue
python: $(OUT)/tk_epilogue.so
$(OUT)/gemm_epilogue: $(EPI)/standalone.cpp tests/common/test.hpp $(EPI_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_epilogue.so: $(EPI)/binding.cpp $(EPI_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/gemm_epilogue.d $(OUT)/tk_epilogue.so.d
ifeq ($(HCU_ARCH),gfx938)
FP8 := kernels/hcu/gemm/fp8fp32
FP8_HEADERS := $(wildcard $(FP8)/*.cuh)
FP8_FLAGS := -mllvm -enable-num-vgprs-512
standalone: $(OUT)/gemm_fp8
python: $(OUT)/tk_fp8.so
$(OUT)/gemm_fp8: $(FP8)/standalone.cpp tests/common/test.hpp $(FP8_HEADERS) $(CONFIG) $(HEADERS) $(GEMM_HEADERS)
	$(HIPCXX) $(FLAGS) $(FP8_FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/tk_fp8.so: $(FP8)/binding.cpp $(FP8_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS) $(GEMM_HEADERS)
	$(HIPCXX) $(FLAGS) $(FP8_FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
-include $(OUT)/gemm_fp8.d $(OUT)/tk_fp8.so.d
endif
.PHONY: all headers unit standalone python check upstream upstream-fp16
all: headers unit standalone
BRIDGE := kernels/hcu/bridge
BRIDGE_HEADERS := $(wildcard $(BRIDGE)/*.cuh)
standalone: $(OUT)/bridge
$(OUT)/bridge: $(BRIDGE)/standalone.cpp $(BRIDGE_HEADERS) $(TRAIN_HEADERS) $(MOE_HEADERS) $(MLA_HEADERS) $(CONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
-include $(OUT)/bridge.d

headers: $(OUT)/headers.o
	HIPCXX=$(HIPCXX) bash tests/unit/hcu/headers.sh $(OUT) $(FLAGS)
$(OUT)/headers.o: tests/unit/hcu/headers.cpp $(BRIDGE_HEADERS) $(TRAIN_HEADERS) $(MOE_HEADERS) $(MLA_HEADERS) $(INT8_HEADERS) $(BWD_HEADERS) $(EPI_HEADERS) $(FP8_HEADERS) $(OPS_HEADERS) $(CONFIG) $(HEADERS) $(GEMM_HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -c $< -o $@
unit: $(OUT)/wave
standalone: $(OUT)/gemm $(OUT)/gemm_fp16 $(OUT)/ops
$(OUT)/ops: $(OPS)/standalone.cpp $(CONFIG) $(HEADERS) $(OPS_HEADERS) tests/common/test.hpp
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $< -o $@
$(OUT)/wave: tests/unit/hcu/wave.cpp tests/unit/hcu/integer.hpp
$(OUT)/gemm: $(KERNEL)/standalone.cpp $(KERNEL)/kernel.cuh
$(OUT)/gemm_fp16: $(FP16)/standalone.cpp $(FP16)/kernel.cuh
$(OUT)/gemm $(OUT)/gemm_fp16: $(GEMM_HEADERS)
$(OUT)/wave $(OUT)/gemm $(OUT)/gemm_fp16: $(CONFIG) $(HEADERS) tests/common/test.hpp
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d $(filter %.cpp,$^) -o $@
python: $(OUT)/tk_kernel.so $(OUT)/tk_ops.so
$(OUT)/tk_ops.so: $(OPS)/binding.cpp $(OPS_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
$(OUT)/tk_kernel.so: $(KERNEL)/binding.cpp $(GEMM_HEADERS) $(CONFIG) $(PYCONFIG) $(HEADERS)
	$(HIPCXX) $(FLAGS) -MMD -MF $@.d -shared -fPIC $$($(PYTHON) -m pybind11 --includes | sed 's/-I/-isystem /g') $< -o $@
check: all python
	$(OUT)/bridge
	$(OUT)/train
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(TRAIN)/test.py
	$(OUT)/moe
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(MOE)/test.py
	$(OUT)/attn_mla
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(MLA)/test.py
	$(OUT)/gemm_int8
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(INT8)/test.py
	$(OUT)/ops_bwd
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(BWD)/test.py
	$(OUT)/gemm_epilogue
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(EPI)/test.py
	$(OUT)/wave
	$(OUT)/gemm
	$(OUT)/gemm_fp16
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(FP16)/test.py
	$(OUT)/ops
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(OPS)/test.py
ifeq ($(HCU_ARCH),gfx938)
	$(OUT)/gemm_fp8
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(FP8)/test.py
endif
upstream: python
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(KERNEL)/test.py --upstream
upstream-fp16: python
	PYTHONPATH=$(abspath $(OUT)) $(PYTHON) $(FP16)/test.py --upstream
# headers.o lists all headers explicitly. Its depfile is for the dependency audit.
-include $(OUT)/wave.d $(OUT)/gemm.d $(OUT)/gemm_fp16.d $(OUT)/tk_kernel.so.d $(OUT)/ops.d $(OUT)/tk_ops.so.d
