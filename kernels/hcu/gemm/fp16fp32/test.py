# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests" / "common"))
from gemm_cases import main

SHAPES = [(64, 64, 32), (128, 192, 96), (192, 128, 96),
          (512, 1024, 1024), (1024, 512, 1024), (128, 128, 2048), (256, 512, 8192)]

if __name__ == "__main__":
    main(torch.float16, SHAPES)
