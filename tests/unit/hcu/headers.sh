#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

set -euo pipefail
out=$1; shift
arch=${HCU_ARCH:?}
if [[ $arch == gfx936 ]]; then other=gfx938; else other=gfx936; fi
for file in include/kittens.cuh $(find include/hcu -name '*.cuh' ! -path "*/arch/$other/*" | sort); do
    echo "#include \"${file#include/}\"" > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS $file"
done
for header in bridge/{tensor,mla,moe,train,aiter} train/{common,workspace,activation,loss,matrix,kernel} moe/{common,grouped,routing,reorder,kernel} mla/{common,workspace,stream,matrix,decode,work,kernel} gemm/int8fp32/{common,tile,quant} ops_bwd/common ops_bwd/workspace rotary/backward softmax/backward layernorm/backward attn/bwd_core attn/backward ops_bwd/kernel ops/tensor ops/rows rotary/kernel softmax/kernel layernorm/kernel attn/varlen attn/long attn/kernel attn/paged attn/decode gemm/epilogue/{apply,tile,kernel}; do
    echo "#include \"kernels/hcu/$header.cuh\"" > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent $header"
done
types=(bf16fp32 fp16fp32 int8fp32)
if [[ $arch == gfx938 ]]; then
    types+=(fp8fp32)
    echo '#include "kernels/hcu/train/fp8.cuh"' > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent train/fp8"
    echo '#include "kernels/hcu/moe/fp8.cuh"' > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent moe/fp8"
    echo '#include "kernels/hcu/mla/fp8.cuh"' > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent mla/fp8"
    echo '#include "kernels/hcu/mla/v40.cuh"' > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent mla/v40"
    echo '#include "kernels/hcu/attn/fp8.cuh"' > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent attn/fp8"
fi
for dtype in "${types[@]}"; do
    echo "#include \"kernels/hcu/gemm/$dtype/kernel.cuh\"" > "$out/one.cpp"
    "$HIPCXX" "$@" -c "$out/one.cpp" -o "$out/one.o"
    echo "PASS independent $dtype"
done
"$HIPCXX" "$@" -DFP16_FIRST -c tests/unit/hcu/headers.cpp -o "$out/reverse.o"
echo "PASS both GEMM include orders"
tags=(BAD_BRIDGE_LABEL BAD_TRAIN_MIX BAD_TRAIN_INDEX BAD_TRAIN_GLU BAD_MOE_MIX BAD_MOE_SCORE BAD_MOE_OUT BAD_MLA_CSR BAD_MLA_WORK BAD_MLA_MIX BAD_MLA_TYPE BAD_SCALED_INT32 BAD_RAW_FLOAT BAD_BYTE_ROW BAD_BYTE_COL BAD_BYTE_SIGN BAD_BYTE_ACC BAD_BYTE_NATIVE BAD_ATTN_BWD_MIX BAD_ATTN_BWD_LSE BAD_ATTN_BWD_KV BAD_BWD_TYPE BAD_BWD_MIX BAD_BWD_BOOL BAD_EPILOGUE_TYPE BAD_EPILOGUE_MIX BAD_MASK_LAYOUT BAD_MASK_TYPE BAD_MASK_LENGTH BAD_MASK_CONST
      BAD_TYPE BAD_LAYOUT BAD_HALF_LAYOUT BAD_HALF_ACC BAD_MIXED_MMA
      BAD_FLOAT_MMA BAD_TRANSPOSE BAD_SLICE
      BAD_AB_LAYOUT BAD_AB_K BAD_ABt_LAYOUT BAD_ABt_K BAD_AtB_LAYOUT BAD_AtB_K BAD_AtBt_LAYOUT BAD_AtBt_K
      BAD_RV BAD_SV BAD_AXIS BAD_STORE_AXIS
      BAD_ROW_MAX_LAYOUT BAD_ROW_MAX_LENGTH BAD_ROW_MAX_DTYPE
      BAD_COL_MAX_LAYOUT BAD_COL_MAX_LENGTH BAD_COL_MAX_DTYPE
      BAD_SUB_ROW_LAYOUT BAD_SUB_ROW_LENGTH BAD_SUB_ROW_DTYPE
      BAD_SUB_COL_LAYOUT BAD_SUB_COL_LENGTH BAD_SUB_COL_DTYPE
      BAD_LOAD_COORD BAD_STORE_COORD BAD_GROUP_COORD BAD_ST_SHAPE)
if [[ $arch == gfx936 ]]; then tags+=(BAD_QUANT_FP8 BAD_INTEGER_STORE BAD_INTEGER_MMA BAD_MASK_NATIVE BAD_NATIVE_STORE BAD_NATIVE_MMA BAD_NATIVE_INPUT); fi
if [[ $arch == gfx938 ]]; then
    tags+=(BAD_TRAIN_FP8 BAD_MOE_FP8 BAD_MLA_FP8_OUT BAD_FP8_ATTN_TYPE BAD_FP8_ROW BAD_FP8_COL BAD_FP8_SWAP BAD_FP8_SLICE BAD_FP8_K BAD_FP8_BF BAD_FP8_HF)
else
    tags+=(BAD_TRAIN_HEADER BAD_MOE_HEADER BAD_MLA_HEADER BAD_MLA_V40 BAD_FP8_ATTN BAD_FP8_TARGET BAD_FP8_HEADER BAD_FP8_GEMM)
fi
for tag in "${tags[@]}"; do
    if "$HIPCXX" "$@" -D"$tag" -c tests/unit/hcu/headers.cpp -o "$out/$tag.o" >"$out/$tag.log" 2>&1; then
        echo "unexpected success $tag"; exit 1
    fi
    case "$tag" in
        BAD_TRAIN_HEADER) expected="OCP FP8 training requires KITTENS_GFX938" ;;
        BAD_BRIDGE_LABEL|BAD_TRAIN_*) expected="no matching function for call" ;;
        BAD_MOE_HEADER) expected="OCP FP8 MoE requires KITTENS_GFX938" ;;
        BAD_MOE_*) expected="no matching function for call" ;;
        BAD_MLA_V40) expected="MLA v4.0 requires KITTENS_GFX938" ;;
        BAD_MLA_HEADER) expected="OCP FP8 MLA requires KITTENS_GFX938" ;;
        BAD_MLA_*) expected="no matching function for call" ;;
        BAD_ATTN_BWD_*) expected="no matching function for call" ;;
        BAD_BWD_TYPE) expected="constraints not satisfied" ;;
        BAD_BWD_MIX) expected="no matching function for call to 'softmax'" ;;
        BAD_BWD_BOOL) expected="deleted" ;;
        BAD_EPILOGUE_TYPE) expected="constraints not satisfied" ;;
        BAD_EPILOGUE_MIX) expected="no matching function for call to 'launch'" ;;
        BAD_FP8_ATTN) expected="OCP FP8 attention requires KITTENS_GFX938" ;;
        BAD_FP8_ATTN_TYPE) expected="no matching constructor" ;;
        BAD_FP8_GEMM) expected="Scaled FP8 GEMM requires KITTENS_GFX938" ;;
        BAD_FP8_HEADER) expected="OCP FP8 requires KITTENS_GFX938" ;;
        BAD_SCALED_INT32|BAD_RAW_FLOAT) expected="no matching function for call to 'launch'" ;;
        BAD_QUANT_FP8) expected="no member named 'fp8e4m3'" ;;
        BAD_FP8_TARGET) expected="no type named 'fp8e4m3'" ;;
        BAD_FP8_ROW|BAD_FP8_COL|BAD_FP8_SWAP) expected="Invalid FP8 tile dimensions" ;;
        BAD_FP8_SLICE) expected="Invalid register row slice" ;;
        BAD_FP8_K|BAD_FP8_BF|BAD_FP8_HF) expected="no matching function for call to 'mma_ABt'" ;;
        BAD_MASK_*) expected="no matching function for call to 'tril'" ;;
        BAD_AB_*) expected="no matching function for call to 'mma_AB'" ;;
        BAD_ABt_*) expected="no matching function for call to 'mma_ABt'" ;;
        BAD_AtB_*) expected="no matching function for call to 'mma_AtB'" ;;
        BAD_AtBt_*) expected="no matching function for call to 'mma_AtBt'" ;;
        BAD_RV|BAD_SV) expected='Invalid vector length' ;;
        BAD_AXIS|BAD_STORE_AXIS) expected='Invalid tile axis' ;;
        BAD_ROW_MAX_*|BAD_COL_MAX_*|BAD_SUB_ROW_*|BAD_SUB_COL_*)
            op=${tag#BAD_}
            op=${op%_*}
            expected="no matching function for call to '${op,,}'" ;;
        BAD_TRANSPOSE) expected="In-place transpose requires a square tile" ;;
        BAD_SLICE) expected="Invalid register row slice" ;;
        BAD_BYTE_ROW|BAD_BYTE_COL) expected="integer byte tile dimensions" ;;
        BAD_INTEGER_STORE|BAD_NATIVE_STORE) expected="Convert native MMAC layout" ;;
        BAD_BYTE_SIGN|BAD_BYTE_ACC|BAD_INTEGER_MMA|BAD_FLOAT_MMA|BAD_NATIVE_MMA|BAD_HALF_ACC|BAD_MIXED_MMA) expected="no matching function for call to 'mma_ABt'" ;;
        BAD_ST_SHAPE)
            # Clang may print the alias parameters R/C instead of Rows/Cols.
            grep -Eq "deduced conflicting values for parameter '(R|Rows)' .*32.*64" "$out/$tag.log"
            grep -Eq "deduced conflicting values for parameter '(C|Cols)' .*32.*16" "$out/$tag.log"
            expected="no matching function for call to 'load'" ;;
        BAD_GROUP_COORD) expected='Coordinate must be in elements or match the shared tile' ;;
        BAD_*_COORD) expected='Coordinate must be in elements or match the register tile' ;;
        *) expected='Supported fragments' ;;
    esac
    grep -q "$expected" "$out/$tag.log"
    echo "PASS reject $tag"
done
for target in gfx928 gfx942 gfx946; do
    # This isolated dry run doesn't inherit the parent's jobserver descriptors.
    if MAKEFLAGS= make -n HCU_ARCH="$target" unit >"$out/$target.log" 2>&1; then exit 1; fi
    grep -q 'not enabled' "$out/$target.log"
    echo "PASS reject $target"
done
for tag in BOTH MISSING MISMATCH; do
    args=(-U"KITTENS_${arch^^}")
    expected="Select exactly one HCU architecture"
    case $tag in
        BOTH) args=(-D"KITTENS_${other^^}") ;;
        MISMATCH) args+=(-D"KITTENS_${other^^}"); expected="HipKittens-das requires $other" ;;
    esac
    if "$HIPCXX" "$@" "${args[@]}" -c tests/unit/hcu/headers.cpp -o "$out/$tag.o" >"$out/$tag.log" 2>&1; then exit 1; fi
    grep -Fq "$expected" "$out/$tag.log"
    echo "PASS reject $tag"
done
if grep -E '/HipKittens/|pybind11|/torch/' "$out/headers.o.d"; then exit 1; fi
echo "PASS check core dependencies"
