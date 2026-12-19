#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

# Run in a dedicated checkout after choosing idle devices. Never changes the device mask.
set -euo pipefail
cd "$(dirname "$0")/.."
export HCU_ARCH=${HCU_ARCH:?set HCU_ARCH=gfx936 or gfx938}
[[ $HCU_ARCH == gfx938 || $HCU_ARCH == gfx936 ]] || exit 2
export HIPCXX=${HIPCXX:-${DTK_ROOT:-/opt/dtk}/bin/hipcc}
export PYTHON=${PYTHON:-python3}
out=build/$HCU_ARCH
export PYTHONPATH="$PWD/$out"
mkdir -p "$out/asm"
export EXTRA_FLAGS=-Rpass-analysis=kernel-resource-usage
{
    date -Is
    pwd
    hostname
    echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
    echo "HIPCXX=$HIPCXX"
    "$HIPCXX" --version | sed -E 's/\(http.*//'
    "$PYTHON" -c 'import sys, torch, pybind11; print(sys.version, torch.__version__, torch.version.hip, pybind11.__version__)'
} | tee "$out/env.log"
make -nB check > "$out/dry-run.log"
make -B -j4 headers unit standalone python 2>&1 | tee "$out/build.log"
(
    cd "$out/asm"
    "$HIPCXX" -x hip -std=c++20 -O3 -Wall -Wextra -I../../../include -I../../.. \
        -DKITTENS_HCU -DKITTENS_"${HCU_ARCH^^}" --offload-arch="$HCU_ARCH" -save-temps \
        ../../../kernels/hcu/gemm/bf16fp32/standalone.cpp -o gemm
    grep -E 'global_load|flat_load|ds_write|s_waitcnt|s_barrier|v_mmac|[sv]gpr_spill' ./*"$HCU_ARCH".s > ../instructions.log
)
ldd "$out/tk_kernel.so" > "$out/ldd.log"
ldd "$out/tk_ops.so" >> "$out/ldd.log"
extra=()
if [[ $HCU_ARCH == gfx938 ]]; then
    ldd "$out/tk_fp8.so" >> "$out/ldd.log"
    extra=("$out/gemm_fp8" "$out/tk_fp8.so")
fi
if grep -Ei 'libtorch|libhipblaslt|not found' "$out/ldd.log"; then exit 1; fi
sha256sum "$out"/{tk_kernel.so,wave,gemm,gemm_fp16,tk_ops.so,ops} "${extra[@]}" | tee "$out/binaries.sha256"
"$out/wave" 2>&1 | tee "$out/wave.log"
"$out/gemm" 2>&1 | tee "$out/gemm.log"
"$out/gemm_fp16" 2>&1 | tee "$out/gemm_fp16.log"
"$PYTHON" -u kernels/hcu/gemm/bf16fp32/test.py 2>&1 | tee "$out/python.log"
"$PYTHON" -u kernels/hcu/gemm/fp16fp32/test.py 2>&1 | tee "$out/python_fp16.log"
"$out/ops" 2>&1 | tee "$out/ops.log"
"$PYTHON" -u kernels/hcu/ops/test.py 2>&1 | tee "$out/test_ops.log"
if [[ $HCU_ARCH == gfx938 ]]; then
    "$out/gemm_fp8" 2>&1 | tee "$out/gemm_fp8.log"
    "$PYTHON" -u kernels/hcu/gemm/fp8fp32/test.py 2>&1 | tee "$out/python_fp8.log"
fi
for dtype in bf16fp32 fp16fp32; do
    "$PYTHON" -u "kernels/hcu/gemm/$dtype/test_tails.py" 2>&1 | tee "$out/tails_$dtype.log"
done
echo "Required checks passed. Running both upstream suites."
status=0
for dtype in bf16fp32 fp16fp32; do
    rc=0
    "$PYTHON" -u "kernels/hcu/gemm/$dtype/test.py" --upstream 2>&1 | tee "$out/upstream_$dtype.log" || rc=$?
    echo "$rc" > "$out/upstream_$dtype.rc"
    if ((rc)); then status=$rc; fi
done
exit "$status"
