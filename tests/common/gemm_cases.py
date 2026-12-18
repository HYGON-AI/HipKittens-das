# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Run from the project root with PYTHONPATH=build/$HCU_ARCH."""
import argparse
import hashlib
import random
import os
from pathlib import Path

import torch
import tk_kernel

UPSTREAM = [(8192, 8192, 8192), (4096, 8192, 2048), (8192, 4096, 2048),
            (8192, 2048, 4096), (512, 1024, 1024), (512, 1024, 2048),
            (2048, 1024, 512)]


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def diagnose(actual, expected, atol, rtol=1e-2):
    out, ref = actual.float(), expected.float()
    diff = (out - ref).abs()
    bad = ~torch.isfinite(out) | (diff > atol + rtol * ref.abs())
    count = bad.sum().item()
    msg = f"max_abs={diff.max().item():.9g} bad={count}/{out.numel()}"
    if count:
        i, j = bad.nonzero()[0].tolist()
        msg += f" first=({i},{j}) got={out[i,j].item()} ref={ref[i,j].item()}"
    return count, msg


def run_case(shape, mode, stream, device, dtype, pad=17):
    m, n, k = shape
    with torch.cuda.stream(stream):
        def sample(rows):
            v = torch.empty((rows, k), device=device, dtype=torch.float32)
            if mode == "center":
                return v.uniform_(-1, 1).to(dtype)
            if mode == "positive":
                return v.uniform_(0.1, 1.1).to(dtype)
            v.zero_()
            v[:, 32*mode:32*(mode+1)] = mode+1
            return v.to(dtype)

        a, bt = sample(m), sample(n)
        # A contiguous view can have a nonzero storage offset.
        guard = torch.full((m*n+2*pad,), -123., dtype=dtype, device=device)
        c = guard[pad:-pad].view(m, n)
        c.fill_(float("nan"))
        result = tk_kernel.dispatch_micro(a, bt, c)
        require(result is None, "dispatch must write C and return None")
        observed = c.clone()
        expected = (a.float() @ bt.float().T).to(dtype)
        protected = (guard[:pad] == -123).all() & (guard[-pad:] == -123).all()
    stream.synchronize()
    count, msg = diagnose(observed, expected, 1e-3, 1e-3 if dtype == torch.float16 else 1e-2)
    print(f"case={shape} mode={mode} pad={pad} device={device} stream={stream.cuda_stream} {msg}")
    require(protected.item() and count == 0, msg)
    if isinstance(mode, int):
        require(torch.equal(observed, expected), "stage isolation failure")


def check_rounding():
    expected = torch.tensor([0x7bff, 0x7bff, 0x7c00, -1024, 1, -32767, 0x7c00, -1024],
                            device="cuda", dtype=torch.int16)
    for m, n, k in [(128,128,2048), (1024,1024,64), (2048,2048,1024)]:
        x = torch.zeros((m, k), dtype=torch.float16, device="cuda")
        y = torch.ones((n, k), dtype=x.dtype, device=x.device)
        x[:, 0] = torch.tensor([65504, 65504, 65504, -65504, 2**-24, -2**-24, 65504, -65504],
                               dtype=x.dtype, device=x.device).repeat(m//8)
        x[1::8, -2] = -2**-8
        for row, value in [(1,16), (2,16), (3,-16), (6,32), (7,-32)]:
            x[row::8, -1] = value
        c = torch.full((m,n), float("nan"), dtype=x.dtype, device=x.device)
        tk_kernel.dispatch_micro(x, y, c)
        bits = expected.repeat(m//8)[:, None].expand(m,n)
        require(torch.equal(c.view(torch.int16), bits), "FP16 rounding or overflow")
    print("PASS FP16 rounding, signed overflow and subnormals")


def rejected(dtype):
    def tensor(*dims, device="cuda:0"):
        return torch.ones(*dims, device=device, dtype=dtype)

    expected = "float16" if dtype == torch.float16 else "bfloat16"
    cases = []
    for m, n, k in [(0,64,32), (64,0,32), (64,64,0)]:
        cases.append((tensor(m,k), tensor(n,k), tensor(m,n), "positive"))
    a, b, c = tensor(64,32), tensor(64,32), tensor(64,64)
    cases += [(None,b,c,"tensor"), (a.cpu(),b,c,"GPU"), (a.float(),b,c,"bfloat16 or float16"),
              (a,b.float(),c,expected), (a,b,c.float(),expected),
              (a.unsqueeze(0),b,c,"rank"), (a,tensor(32,64).T,c,"contiguous"),
              (a,b,c.T,"contiguous"), (a,tensor(64,64),c,"expected"),
              (a,b,tensor(64,128),"expected")]
    raw = tensor(65*35+1)
    tail = raw[1:1+65*7].view(65,7)
    cases += [(raw[:-1].view(65,35),tensor(7,35),tail,"overlap"),
              (tensor(65,35),raw[:7*35].view(7,35),tail,"overlap"),
              (tensor(65,35),tensor(7,34),tail,"expected")]
    square = tensor(64,64)
    cases.append((square,square,square,"overlap"))
    multi = torch.cuda.device_count() > 1
    if multi:
        cases.append((a,b.to("cuda:1"),c,"same GPU"))
        other = tensor(64,64,device="cuda:1")
        cases.append((other,other,other,"overlap"))
    if dtype == torch.float16:
        # Reject both directions of mixed input/output without writing C.
        cases += [(a, b.bfloat16(), c, "float16"), (a, b, c.bfloat16(), "float16"),
                  (a.bfloat16(), b, c, "bfloat16"), (a.bfloat16(), b.bfloat16(), c, "bfloat16")]
    for a, b, c, reason in cases:
        before = c.clone()
        original = torch.cuda.current_device()
        try:
            tk_kernel.dispatch_micro(a, b, c)
        except ValueError as exc:
            require(reason in str(exc), str(exc))
        else:
            raise AssertionError("accepted " + reason)
        require(torch.equal(before, c), "changed output on error")
        require(torch.cuda.current_device() == original, "device leaked on error")
    return len(cases)


def required(dtype, shapes):
    torch.manual_seed(0)
    count = 0
    side = torch.cuda.Stream(device=0)
    for stream in [torch.cuda.default_stream(0), side]:
        for shape in shapes:
            modes = ["center", "positive"] + ([0, 1, 2] if shape[2] == 96 else [])
            for mode in modes:
                run_case(shape, mode, stream, "cuda:0", dtype)
                count += 1
    for shape in [(65,64,32), (64,65,32), (64,64,48), (1,1,1), (63,64,32),
                  (64,64,31), (64,64,33), (65,63,35), (127,193,95), (193,127,97)]:
        run_case(shape, "center", side, "cuda:0", dtype)
        count += 1
    if dtype == torch.float16:
        # Aligned vector stores for S, L, S1 and T32, plus both split regimes.
        for shape in [(1024,1024,128), (2048,2048,544), (2048,2048,512),
                      (2048,2048,1024), (128,128,2048), (256,512,8192)]:
            run_case(shape, "center", side, "cuda:0", dtype, pad=8)
            count += 1
        check_rounding()
    invalid = rejected(dtype)
    multi = torch.cuda.device_count() > 1
    if multi:
        # The active device must remain 0 across a launch on the other device.
        a = torch.ones((64, 32), device="cuda:1", dtype=dtype)
        c = torch.empty((64, 64), device="cuda:1", dtype=dtype)
        tk_kernel.dispatch_micro(a, a, c)
        require(torch.cuda.current_device() == 0, "device leaked on success")
        require((c == 32).all().item(), "secondary device output mismatch")
    torch.cuda.synchronize()
    print(f"PASS python={count} rejected={invalid} multi_device={multi} "
          f"failed=0 skipped_multi={int(not multi)}")


def investigate(a, bt, c, ref):
    dtype = a.dtype
    # Same operands, different physical B storage. These extra results never
    # replace the upstream check. Use bounded chunks for the CPU reference.
    rows, cols = (~torch.isclose(c, ref, rtol=1e-2)).nonzero(as_tuple=True)
    left, right = c[rows, cols].double().cpu(), ref[rows, cols].double().cpu()
    pieces = []
    for start in range(0, rows.numel(), 256):
        x = a[rows[start:start+256]].cpu().double()
        y = bt[cols[start:start+256]].cpu().double()
        pieces.append((x*y).sum(1))
    exact = torch.cat(pieces)
    i, j = rows[0].item(), cols[0].item()
    print(f"first=({i},{j}) got={left[0].item()} torch={right[0].item()} fp64_dot={exact[0].item()}")
    dx, dy = (left-exact).abs(), (right-exact).abs()
    print(f"fp64_points={rows.numel()} max_abs_dot={exact.abs().max().item():.9g} "
          f"hk_max_err={dx.max().item():.9g} torch_max_err={dy.max().item():.9g} "
          f"hk_closer={(dx<dy).sum().item()} torch_closer={(dy<dx).sum().item()} "
          f"ties={(dx==dy).sum().item()}")
    for label, alt in [("Bt.T", a @ bt.T), ("fp32", (a.float() @ bt.float().T).to(dtype))]:
        print(f"compare={label} hk_unequal={(c!=alt).sum().item()} "
              f"torch_unequal={(ref!=alt).sum().item()} "
              f"hk_bad_at_orig_tol={(~torch.isclose(c,alt,rtol=1e-2)).sum().item()}")


def upstream_case(shape, dtype):
    m, n, k = shape
    a = torch.randn(m, k, dtype=dtype, device="cuda:0")
    b = torch.randn(k, n, dtype=dtype, device="cuda:0")
    bt = b.t().contiguous()
    c = torch.empty(m, n, dtype=dtype, device="cuda:0")
    ref = torch.matmul(a, b)
    tk_kernel.dispatch_micro(a, bt, c)
    original = torch.allclose(c, ref, rtol=1e-2)
    strict_bad = (~torch.isclose(c, ref, rtol=1e-2)).sum().item()
    extra_bad, msg = diagnose(c, ref, 1e-2)
    diff = (c.float() - ref.float()).abs()
    near = torch.where(ref.float().abs() < 1e-2, diff, 0.).max().item()
    norm = torch.linalg.vector_norm(ref.float()).item()
    l2 = torch.linalg.vector_norm(diff).item()
    metrics = f"relative_l2={l2/norm:.8g}" if norm else f"absolute_l2={l2:.8g}"
    print(f"upstream={shape} allclose={original} original_bad={strict_bad} "
          f"diagnostic_atol=0.01 {msg} near_max={near:.8g} {metrics}")
    if dtype == torch.float16:
        expected = (a.float() @ bt.float().T).half()
        tight, stats = diagnose(c, expected, 1e-3, 1e-3)
        print(f"FP32 reference rounded to FP16 {stats}")
        require(tight == 0, stats)
    if not original:
        investigate(a, bt, c, ref)
    return original and extra_bad == 0


def upstream(dtype):
    torch.manual_seed(0)
    random.seed(0)
    passed = sum(upstream_case(s, dtype) for s in UPSTREAM)
    print(f"upstream passed={passed} failed={len(UPSTREAM)-passed} skipped=0")
    require(passed == len(UPSTREAM), "upstream numerical regression")


def main(dtype, shapes):
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    path = Path(tk_kernel.__file__).resolve()
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    require(arch in ("gfx936","gfx938") and arch == os.environ.get("HCU_ARCH",arch), arch)
    require(path.parent == (Path.cwd() / "build" / arch).resolve(), str(path))
    print(f"module={path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    print(f"torch={torch.__version__} hip={torch.version.hip} seed=0 device={torch.cuda.get_device_name(0)}")
    if dtype == torch.float16:
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.upstream:
        upstream(dtype)
    else:
        required(dtype, shapes)
