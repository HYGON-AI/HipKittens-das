# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""OCP scaled GEMM contracts, including mixed formats and stream isolation."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import Barrier

import torch
import tk_kernel
import tk_ops
from tk_fp8 import dispatch_scaled_mm as scaled

INPUTS = (torch.float8_e4m3fn, torch.float8_e5m2)
OUTPUTS = (torch.bfloat16, torch.float16, torch.float32)
CASES = (
    (1, 1, 1), (1, 135, 96), (129, 1, 17), (17, 33, 65), (127, 129, 97),
    (513, 1025, 2017), (17, 19, 32771), (64, 64, 64), (256, 128, 384),
    (64, 64, 32768), (256, 512, 8192), (1024, 1024, 128), (2048, 2048, 64),
)


def operand(n, k, dtype, offset):
    x = torch.randint(-5, 6, (n*k+offset,), device="cuda", dtype=torch.int32)
    return x.float().to(dtype)[offset:].view(n, k)


def check(shape, ta, tb, rows):
    m, n, k = shape
    a, bt = operand(m, k, ta, 17), operand(n, k, tb, 17)
    sa = torch.randn((m, 1) if rows else (), device="cuda") * .125
    sb = torch.randn((1, n) if rows else (1,), device="cuda") * .125
    # Integer dot products are exact even if the summation is partitioned.
    ref = ((a.float() @ bt.float().T) * sa) * sb
    for dtype in OUTPUTS:
        for pad in (16, 17):
            buf = torch.full((m*n+2*pad,), -123., dtype=dtype, device="cuda")
            out = buf[pad:-pad].view(m, n).fill_(float("nan"))
            left, right = (sa.flatten(), sb.flatten()) if pad == 17 else (sa, sb)
            scaled(a=a, bt=bt, out=out, scale_a=left, scale_b=right)
            assert torch.equal(out, ref.to(dtype)), (ta, tb, dtype, shape, rows, pad)
            assert (buf[:pad] == -123).all() and (buf[-pad:] == -123).all()


def negatives():
    a, b = (operand(64, 64, t, 0) for t in INPUTS)
    c = torch.full((64, 64), -123., device="cuda")
    s = torch.ones((), device="cuda")
    args = [a, b, c, s, s]
    r = torch.ones(64, device="cuda")
    bad = []
    for i in (0, 1):
        for dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.uint8,
                      torch.int8, torch.float16):
            bad.append({i: torch.empty_like(a, dtype=dtype)})
    for i, x in enumerate(args):
        for value in (None, x.cpu(), torch._neg_view(x), x.reshape(-1)[:0]):
            bad.append({i: value})
        bad.append({i: x.T if i < 3 else r.repeat(2)[::2]})
        if torch.cuda.device_count() > 1:
            bad.append({i: x.to("cuda:1")})
    bad.extend([{0: a.flatten()}, {1: b[:63]}, {2: c[:63]}, {2: c.int()},
                {0: a[:63]}, {0: a.view(32, 128)}, {3: r}, {4: r},
                {3: r, 4: r[:63]}, {3: r[None], 4: r}, {3: r, 4: r[:, None]},
                {3: s.half()}, {4: s.bfloat16()}, {4: r.view(2, 2, 16)}])
    for i in (0, 1):
        bad.append({i: c.view(INPUTS[i]).flatten()[17:17+4096].view(64, 64)})
    for i in (3, 4):
        bad.append({i: c[-1, -1]})
    for changes in bad:
        call = [changes.get(i, x) for i, x in enumerate(args)]
        saved = call[2].clone() if torch.is_tensor(call[2]) else None
        try:
            scaled(*call)
        except (ValueError, TypeError, RuntimeError):
            pass
        else:
            raise AssertionError(f"accepted invalid arguments {changes.keys()}")
        if saved is not None:
            assert torch.equal(saved, call[2])
        assert (c == -123).all() and torch.cuda.current_device() == 0
    return len(bad)


def groups():
    # Signed dyadic scales make every group sum exact in FP32.
    count = 0
    for m, n, k in ((1, 1, 1), (17, 33, 65), (64, 64, 128), (127, 129, 97),
                    (256, 128, 384), (2048, 2048, 64), (2048, 2176, 192),
                    (513, 1025, 2017), (64, 64, 32768)):
        mg, ng, kg = ((d+127)//128 for d in (m, n, k))
        a, b = (operand(d, k, t, 17) for d, t in zip((m, n), INPUTS))
        for mode in ("B128", "F", "B2D", "G128"):
            rows, cols = (mg if mode == "B2D" else m), (n if mode == "G128" else ng)
            sa = torch.randint(-2, 3, (rows, kg), device="cuda").float() / 4
            sb = torch.randint(-2, 3, (cols, kg), device="cuda").float() / 4
            if mode == "F":
                sa = sa.T.contiguous().T
            ref = torch.zeros(m, n, device="cuda")
            for g in range(kg):
                j = slice(g*128, (g+1)*128)
                left, right = sa[:, g], sb[:, g]
                if rows != m:
                    left = left.repeat_interleave(128)[:m]
                if cols != n:
                    right = right.repeat_interleave(128)[:n]
                ref += (a[:, j].float() @ b[:, j].float().T) * left[:, None] * right
            for dtype in OUTPUTS:
                buf = torch.full((m*n+34,), -123., dtype=dtype, device="cuda")
                out = buf[17:-17].view(m, n).fill_(float("nan"))
                scaled(a, b, out, sa, sb, group_k=128)
                assert torch.equal(out, ref.to(dtype)), (mode, m, n, k, dtype)
                if k > 128:
                    out.fill_(float("nan"))
                    scaled(a, b, out, sa, sb)
                    assert torch.equal(out, ref.to(dtype))
                assert (buf[:17] == -123).all() and (buf[-17:] == -123).all()
                count += 1
    return count


def reject_groups():
    a, b = (operand(64, 192, t, 0) for t in INPUTS)
    y = torch.full((64, 64), -123., device="cuda")
    sa = torch.ones(64, 2, device="cuda")
    sb = torch.ones(1, 2, device="cuda")
    f = sa.T.contiguous().T
    bad = [(sa, sb, k) for k in (True, False, 128., 64, 129, "128", 2**80)]
    bad.extend([(sa.flatten(), sb, 128), (sa, sb.flatten(), None), (sa, sb[0, 0], 128),
                (sa, sb.T, 128), (sa[:, :1], sb, 128), (sa[:63], sb, None),
                (torch.ones(2, 65, device="cuda").T[:64], sb, None),
                (torch.ones(2, 128, device="cuda").T[::2], sb, 128),
                (f, sa, 128), (sa, f, 128), (sa.half(), sb, None),
                (torch._neg_view(f), sb, 128), (y[:2].T, sb, 128),
                (sa, y[-1:, -2:], None)])
    if torch.cuda.device_count() > 1:
        bad.append((f.to("cuda:1"), sb, 128))
    for left, right, tag in bad:
        try:
            scaled(a, b, y, left, right, group_k=tag)
        except (ValueError, TypeError, RuntimeError):
            pass
        else:
            raise AssertionError("accepted invalid grouped arguments")
        assert (y == -123).all() and torch.cuda.current_device() == 0
    return len(bad)


def capture():
    a, b = (operand(64, 4096, t, 0) for t in INPUTS)
    s = torch.ones((1, 1), device="cuda")
    y = torch.empty((64, 64), device="cuda")
    scaled(a, b, y, s, s)
    expected = y.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        scaled(a, b, y, s, s)
    for _ in range(10):
        y.fill_(float("nan"))
        graph.replay()
        assert torch.equal(y.view(torch.int32), expected.view(torch.int32))


def concurrent():
    devices = min(2, torch.cuda.device_count())
    barrier = Barrier(4, timeout=90)

    def worker(w):
        before = torch.cuda.current_device()
        jobs = []
        for dev in range(devices):
            for i in range(2):
                stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(stream):
                    k, m = 4096+128*w, 64*(i+1)
                    a, b = (operand(m, k, t, 17) for t in INPUTS)
                    sa, sb = torch.rand(m, 1, device="cuda"), torch.rand(1, m, device="cuda")
                    y = torch.empty(m, m, device="cuda")
                    expected = (a.float() @ b.float().T)*sa*sb
                    x = torch.randn(128, 2048, device="cuda").bfloat16()
                    c = torch.empty(128, 128, dtype=x.dtype, device="cuda")
                    prob = torch.empty_like(c)
                    # K is split into 128-wide groups. Rotate through all layouts.
                    kg = k // 128
                    mode = (w + i + dev) % 4
                    rows, cols = (1 if mode == 2 else m), (m if mode == 3 else 1)
                    left = torch.full((rows, kg), .25, device="cuda")
                    right = torch.full((cols, kg), -.5, device="cuda")
                    if mode == 1:
                        left = left.T.contiguous().T
                    grouped = torch.empty_like(y)
                    gold = (a.float() @ b.float().T) * -.125
                    jobs.append((stream, a, b, sa, sb, y, expected, x, c, prob,
                                 left, right, grouped, gold))
        barrier.wait()
        for step in range(24):
            for stream, a, b, sa, sb, y, expected, x, c, prob, left, right, grouped, gold in jobs:
                with torch.cuda.stream(stream):
                    y.fill_(float("nan"))
                    with torch.cuda.device((stream.device.index+1) % devices):
                        saved = torch.cuda.current_device()
                        active = torch.cuda.current_stream(stream.device)
                        scaled(a, b, y, sa, sb)
                        scaled(a, b, grouped, left, right)
                        if step % 4 == 0:
                            try:
                                alias = grouped.flatten()[:left.numel()].view(left.shape)
                                scaled(a, b, grouped, alias, right)
                            except (ValueError, RuntimeError):
                                pass
                            else:
                                raise AssertionError("accepted overlapping grouped scale")
                        tk_kernel.dispatch_micro(x, x, c)
                        tk_ops.dispatch_softmax(c, prob)
                        assert torch.cuda.current_device() == saved
                        assert torch.cuda.current_stream(stream.device) == active
        for stream, a, b, sa, sb, y, expected, x, c, prob, left, right, grouped, gold in jobs:
            stream.synchronize()
            with torch.cuda.stream(stream):
                assert torch.equal(y.view(torch.int32), expected.view(torch.int32))
                assert torch.equal(grouped, gold)
                assert torch.allclose(c.float(), x.float() @ x.float().T, atol=.02, rtol=.005)
                assert torch.allclose(prob.float(), c.float().softmax(-1), atol=.004, rtol=.005)
        assert torch.cuda.current_device() == before

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    return devices


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.manual_seed(19)
    for args in product(CASES, INPUTS, INPUTS, (False, True)):
        check(*args)
    print(f"PASS FP8 guards={len(CASES)*48} rejected={negatives()}")
    print(f"PASS grouped guards={groups()} rejected={reject_groups()}")
    capture()
    print(f"PASS graph=10 mixed threads=4 streams=2 devices={concurrent()} rounds=24")
