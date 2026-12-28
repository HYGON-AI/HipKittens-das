# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Device contracts and numerical regressions for the separate wave64 extension."""
import math

import torch
import torch.nn.functional as F
from tk_ops import dispatch_attention as attention, dispatch_attention_varlen as varlen
from tk_ops import dispatch_attention_paged as paged, dispatch_attention_paged_varlen as packed_pages
from tk_ops import dispatch_layernorm as layer, dispatch_rmsnorm as rms
from tk_ops import dispatch_rotary as rope, dispatch_softmax as softmax


class Guard:
    def __init__(self, shape, dtype, pad):
        self.buf = torch.full((math.prod(shape) + pad + 17,), -123, dtype=dtype, device="cuda")
        self.value = self.buf[pad:-17].view(shape)
        self.value.fill_(float("nan"))
        self.pad = pad

    def check(self, ref, exact=False):
        assert (self.buf[:self.pad] == -123).all() and (self.buf[-17:] == -123).all()
        if exact:
            assert torch.equal(self.value.view(torch.int16), ref.view(torch.int16))
        else:
            half = self.value.dtype == torch.float16
            torch.testing.assert_close(self.value, ref.to(self.value.dtype), equal_nan=True,
                                       atol=1e-4 if half else 1e-3, rtol=0.002 if half else 0.016)


def sample(shape, dtype, pad):
    return torch.randn(math.prod(shape) + pad, device="cuda", dtype=dtype)[pad:].view(shape)


def rotations(dtype, pad):
    count = 0
    for n in (1, 17, 33):
        for d in (64, 128, 256):
            for h in (d // 2, d // 4, 7):
                shape = (2, 3, n, d)
                x = sample(shape, dtype, pad)
                cos, sin = [sample((n + 3, h), dtype, pad) for _ in range(2)]
                out = Guard(shape, dtype, pad)
                if 2 * h < d:
                    x.view(torch.int16)[..., -1] = 0x7f81
                rope(x, cos, sin, out.value)
                a, b = x[..., :h].float(), x[..., h:2*h].float()
                c, s = cos[:n].float(), sin[:n].float()
                out.check(torch.cat((a*c-b*s, b*c+a*s, x[..., 2*h:].float()), -1))
                assert torch.equal(out.value.view(torch.int16)[..., 2*h:], x.view(torch.int16)[..., 2*h:])
                count += 1
    return count


def probabilities(dtype, pad):
    sizes = (16, 32, 48, 64, 80, 96, 128, 144, 256, 512, 528, 1024, 1040, 2048, 2064, 4096)
    for d in sizes:
        x = sample((19, d), dtype, pad)
        x[0] += 10000
        x[1] -= 10000
        x[2, 1::2] = -torch.inf
        x[3] = -torch.inf
        x[3, -1] = 1
        x[4] = -torch.inf
        x[5, 0] = torch.inf
        x[6, 0] = torch.nan
        y = Guard(x.shape, dtype, pad)
        softmax(x, y.value)
        ref = torch.softmax(x.float(), -1)
        y.check(ref)
        assert y.value[4].isnan().all() and y.value[3, -1] == 1
        valid = y.value[ref.isfinite().all(-1)].float()
        assert (valid >= 0).all()
        assert (valid.sum(-1) - 1).abs().max() < (0.004 if dtype == torch.bfloat16 else 0.0006)
    return len(sizes)


def normalization(dtype, pad):
    count = 0
    for d in (16, 48, 128, 144, 256, 512, 768, 1024, 1536, 2048, 2064, 4096, 4112, 8192):
        x = sample((3, 7, d), dtype, pad)
        r = sample(x.shape, dtype, pad)
        x[0, 0] = 3
        x[0, 1] = 0
        x[0, 2] = 60000
        x[0, 2, 1::2] *= -1
        r[0, :3] = 0
        w, b = [sample((d,), dtype, pad) for _ in range(2)]
        eps = 0.0003
        for center in (False, True):
            saved = None
            for mode in (0, 1, 2):
                residual = r if mode else None
                z = Guard(x.shape, dtype, pad) if mode == 2 else None
                y = Guard(x.shape, dtype, pad)
                args = (y.value, eps, residual, z.value if z else None)
                v = (x.float() + r.float()).to(dtype) if mode else x
                if center:
                    layer(x, w, b, *args)
                    ref = F.layer_norm(v.float(), (d,), w.float(), b.float(), eps)
                else:
                    rms(x, w, *args)
                    ref = F.rms_norm(v.float(), (d,), w.float(), eps)
                y.check(ref)
                assert y.value.isfinite().all()
                if mode == 1:
                    saved = y.value
                elif z:
                    z.check(v, exact=True)
                    assert torch.equal(saved.view(torch.int16), y.value.view(torch.int16))
                count += 1
    return count


def invalid(dtype, cross):
    x = sample((2, 3, 17, 128), dtype, 17)
    out = Guard(x.shape, dtype, 17)
    y = out.value
    w = sample((128,), dtype, 0)
    c = sample((17, 64), dtype, 0)
    other = torch.bfloat16 if dtype == torch.float16 else torch.float16
    storage = sample((x.numel()+1,), dtype, 0)
    left, right = storage[:-1].view_as(x), storage[1:].view_as(x)
    calls = [
        (softmax, None, y), (softmax, x.cpu(), y), (softmax, x.float(), y),
        (softmax, x, y.to(other)), (softmax, x, y.flatten()), (softmax, x.transpose(0, 1), y),
        (softmax, x, y.transpose(0, 1)), (softmax, x, x), (softmax, left, right),
        (softmax, x[:0], y[:0]), (softmax, w, w.clone()),
        (rope, x, c[:-1], c[:-1], y), (rope, x, c, c[:-1], y),
        (rope, x, c[:, :0], c[:, :0], y), (rope, x, c, c.float(), y), (rope, x, c, c, x),
        (rope, x, w.expand(17, 128).contiguous(), w.expand(17, 128).contiguous(), y),
        (rms, x, w[:-1], y), (rms, x, w.to(other), y), (rms, x, w, y, 1e-5, None, x),
        (rms, x, w, y, 1e-5, x[0]), (layer, x, w, w[:-1], y), (layer, x, w, None, y),
        (layer, x, w, w, y, 1e-5, x, x), (layer, x, w, w, left, 1e-5, x, right),
        (layer, x, w, w, y, 1e-5, x.to(other)), (layer, x, w, w, y, 1e-5, x, y),
    ]
    for d in (15, 4112, 8208):
        bad = sample((2, d), dtype, 0)
        calls.append((softmax, bad, bad.clone()))
        if d != 4112:
            calls.append((rms, bad, bad[0], bad.clone()))
    for d in (17, 272):
        bad = sample((1, 1, 17, d), dtype, 0)
        calls.append((rope, bad, c[:, :8].contiguous(), c[:, :8].contiguous(), bad.clone()))
    for eps in (0, -1, math.inf, math.nan):
        calls.extend(((rms, x, w, y, eps), (layer, x, w, w, y, eps)))
    if cross:
        calls.extend(((softmax, x, y.to("cuda:1")), (layer, x, w, w.to("cuda:1"), y)))
    for fn, *args in calls:
        tensors = [out.buf, storage] + [v for v in args if isinstance(v, torch.Tensor)]
        copies = [v.clone() for v in tensors]
        device = torch.cuda.current_device()
        try:
            fn(*args)
        except (ValueError, RuntimeError, TypeError):
            pass
        else:
            raise AssertionError(f"{fn.__name__} accepted invalid arguments")
        assert device == torch.cuda.current_device()
        for v, before in zip(tensors, copies):
            assert torch.equal(v.view(torch.int16), before.view(torch.int16))
    return len(calls)


def attention_ref(q, k, v, causal=False, offset=0, scale=None):
    ratio = q.size(2) // k.size(2)
    keys, values = [x.float().transpose(1, 2).repeat_interleave(ratio, 1) for x in (k, v)]
    scores = q.float().transpose(1, 2) @ keys.transpose(-1, -2)
    scores *= q.size(-1)**-0.5 if scale is None else scale
    if causal:
        cutoff = torch.arange(q.size(1), device=q.device)[:, None] + offset
        scores.masked_fill_(torch.arange(k.size(1), device=q.device) > cutoff, -math.inf)
    probs = scores.softmax(-1).nan_to_num(0)
    return (probs @ values).transpose(1, 2), scores.logsumexp(-1)


def attentions(dtype, pad):
    count = 0
    for d in (32, 64, 128, 256):
        for n, m, heads, offset, scale in (
                (17, 33, 4, None, None), (33, 17, 2, 0, None), (65, 37, 1, -28, -0.25),
                (1, 33, 1, 32, 0.), (17, 37, 2, -(2**31), 1.), (33, 17, 4, 2**31-1, 0.125)):
            q = sample((2, n, 4, d), dtype, pad)
            k, v = [sample((2, m, heads, d), dtype, pad) for _ in range(2)]
            y = Guard(q.shape, dtype, pad)
            z = Guard((2, 4, 1, n) if pad == 17 else (2, 4, n), torch.float32, pad)
            args = offset is not None, offset or 0, scale
            ref, log = attention_ref(q, k, v, *args)
            for step in range(10):
                attention(q, k, v, y.value.fill_(math.nan), *args, lse=z.value.fill_(math.nan))
                if not step:
                    first, lse = y.value.clone(), z.value.clone()
                    diff = (first.float() - ref).norm()
                    assert diff <= (0.009 if dtype == torch.bfloat16 else 0.002) * ref.norm()
                    assert (first.transpose(1, 2)[log.isneginf()] == 0).all()
                    torch.testing.assert_close(lse.view_as(log), log, atol=3e-4, rtol=0)
                y.check(first, exact=True)
                z.check(lse, exact=True)
            count += 1
    return count


def long_attention(dtype):
    # Nq, Nkv, D, H, Hkv, offset, output-only displacement.
    cases = [(129, 1025, 64, 6, 2, -13, 0), (513, 2049, 128, 4, 1, 1536, 0),
             (129, 1025, 128, 4, 2, None, 0), (65, 1031, 256, 4, 1, 0, 0),
             (33, 1024, 64, 4, 1, -(2**63), 0), (513, 1024, 128, 4, 1, 2**63-1, 0),
             (129, 1025, 64, 4, 1, 17, 2), (513, 2049, 128, 4, 1, 1536, 17)]
    for n, m, d, h, hk, off, extra in cases:
        q = sample((1, n, h, d), dtype, 24)
        k, v = [sample((1, m, hk, d), dtype, 24) for _ in range(2)]
        y = Guard(q.shape, dtype, 24 + extra)
        z = Guard((1, h, n), torch.float32, 17)
        ref, log = attention_ref(q, k, v, off is not None, max(-n, min(m, off or 0)))
        attention(q, k, v, y.value, off is not None, off or 0, lse=z.value)
        diff = (y.value.float() - ref).norm()
        assert diff <= (0.009 if dtype == torch.bfloat16 else 0.002) * ref.norm()
        assert (y.value.transpose(1, 2)[log.isneginf()] == 0).all()
        z.check(log)
        torch.testing.assert_close(z.value, log, atol=3e-4, rtol=0)
        gold = y.value.clone()
        attention(q, k, v, y.value.fill_(math.nan), off is not None, off or 0)
        y.check(gold, exact=True)
    return len(cases)


def concurrent_attention():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    ready = Barrier(4, timeout=60)

    def worker(i):
        jobs = []
        for j in range(2):
            device = (i + j) % 2
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                dt = torch.float16 if i % 2 else torch.bfloat16
                dim = (64, 128, 128, 256)[i]
                n = 513 if i == 2 else 129
                q = sample((1, n, 4, dim), dt, 24)
                k, v = [sample((1, 1025, 1, dim), dt, 24) for _ in range(2)]
                out, gold = torch.empty_like(q), torch.empty_like(q)
                attention(q, k, v, gold, causal=bool(j))
                x, prob = q.view(-1, dim), torch.empty_like(out.view(-1, dim))
                ref = torch.softmax(x.float(), -1).to(dt)
                jobs.append((device, stream, q, k, v, out, gold, x, prob, ref))
            stream.synchronize()
        ready.wait()
        for _ in range(10):
            for j, (dev, st, q, k, v, out, gold, x, prob, ref) in enumerate(jobs):
                torch.cuda.set_stream(st)
                torch.cuda.set_device(1-dev)
                softmax(x, prob)
                attention(q, k, v, out.fill_(math.nan), causal=bool(j))
                assert torch.cuda.current_device() == 1-dev and torch.cuda.current_stream(dev) == st
        for dev, st, q, k, v, out, gold, x, prob, ref in jobs:
            st.synchronize()
            assert torch.equal(out.view(torch.int16), gold.view(torch.int16))
            torch.testing.assert_close(prob, ref, rtol=0.016, atol=0.001)
        return jobs

    with ThreadPoolExecutor(4) as pool:
        runs = list(pool.map(worker, range(4)))
    assert len({(dev, st.cuda_stream) for jobs in runs for dev, st, *_ in jobs}) == 8
    print("PASS attention 4 threads, 8 streams, 2 devices, 10 iterations")


def windows(dtype, cross):
    n, h, d = 64, 6, 64
    q = torch.zeros((1, n, h, d), device="cuda", dtype=dtype)
    k = torch.zeros((1, n, 2, d), device=q.device, dtype=dtype)
    v = torch.arange(n, device=q.device, dtype=dtype).view(1, n, 1, 1).expand_as(k).contiguous()
    y, z = Guard(q.shape, dtype, 17), Guard((1, h, n), torch.float32, 17)
    limit = 2**31 - 1
    for off, left, right, first, last in [
            (600_000_000, 600_000_000, 0, True, False),
            (-600_000_000, 0, 600_000_000, False, True),
            (0, limit, limit, False, False)]:
        attention(q, k, v, y.value, causal_offset=off, window_left=left, window_right=right, lse=z.value)
        idx = torch.arange(n, device=q.device)
        lo, hi = (idx if first else 0), (idx if last else n - 1)
        y.check(torch.as_tensor((lo + hi) / 2, device=q.device).view(1, -1, 1, 1).expand_as(q))
        z.check(torch.as_tensor(hi - lo + 1, device=q.device).float().log().expand_as(z.value))

    q, k, v = q[0], k[0], v[0]
    cq = torch.tensor([0, 0, 17, n], dtype=torch.int32, device=q.device)
    ck = torch.tensor([0, 5, 5, n], dtype=torch.int32, device=q.device)
    args = dict(q=q, k=k, v=v, out=y.value[0], cu_seqlens_q=cq, cu_seqlens_k=ck,
                max_seqlen_q=47, max_seqlen_k=59, lse=z.value[0])
    varlen(**args, window_left=0, window_right=0)
    y.check(torch.cat([torch.zeros_like(q[:17]), v[17:].repeat_interleave(3, dim=1)])[None], exact=True)
    z.check(torch.cat([torch.full_like(z.value[..., :17], -math.inf), torch.zeros_like(z.value[..., 17:])], -1))
    nil = torch.empty((0, 2, d), device=q.device, dtype=dtype)
    varlen(q, nil, nil, y.value[0], cq, torch.zeros_like(ck), 47, 0, lse=z.value[0])
    y.check(torch.zeros_like(y.value), exact=True)
    z.check(torch.full_like(z.value, -math.inf))
    bad = [dict(cu_seqlens_q=x) for x in (cq.long(), cq[None], cq.cpu(), cq.repeat(2)[::2],
                                         torch._neg_view(cq), cq[:1], cq[:3], y.value.flatten()[1:9].view(torch.int32))]
    bad += [dict(cu_seqlens_k=z.value.view(torch.int32).flatten()[:4]), dict(max_seqlen_q=0),
            dict(max_seqlen_k=-1), dict(lse=z.value), dict(scale=math.inf), dict(k=k[:1]),
            dict(k=nil, v=nil.float()), dict(out=q), dict(v=v.transpose(1, 2))]
    bad += [{name: True} for name in ("max_seqlen_q", "max_seqlen_k", "window_left", "window_right")]
    if cross:
        bad += [dict(cu_seqlens_k=ck.to("cuda:1")), dict(k=nil.to("cuda:1"), v=nil)]
    for overrides in bad:
        try:
            varlen(**(args | overrides))
        except (TypeError, ValueError, RuntimeError):
            continue
        raise AssertionError(tuple(overrides))
    for name in ("causal_offset", "window_left", "window_right"):
        try:
            attention(q[None], k[None], v[None], y.value, **{name: False})
        except TypeError:
            continue
        raise AssertionError(name)
    print("PASS window and packed attention", dtype, "rejected", len(bad) + 3)


def reject_attention(dtype, cross):
    q = sample((1, 17, 4, 32), dtype, 24)
    k = sample((1, 33, 2, 32), dtype, 24)
    v = torch.randn_like(k)
    y, z = Guard(q.shape, dtype, 24), Guard((1, 4, 17), torch.float32, 17)
    args = dict(q=q, k=k, v=v, out=y.value, lse=z.value)
    tests = [dict(q=q[0]), dict(q=q[:, :0]), dict(q=q.transpose(1, 2)), dict(k=q),
             dict(v=k.float()), dict(v=torch._neg_view(v)), dict(out=q), dict(out=q.float()),
             dict(lse=z.value.half()), dict(lse=z.value.transpose(1, 2)),
             dict(lse=torch._neg_view(z.value)), dict(lse=z.value.view(1, 17, 4)),
             dict(causal_offset=1), dict(scale=math.inf), dict(scale=-math.inf), dict(scale=math.nan)]
    for t in (q, k, v, y.value):
        tests.append(dict(lse=t.view(torch.float32).flatten()[1:69].view(1, 4, 17)))
    bad = sample((1, 17, 4, 48), dtype, 24)
    heads = sample((1, 17, 3, 32), dtype, 24)
    tests.extend([dict(q=bad, k=bad, v=bad, out=torch.empty_like(bad)), dict(k=heads, v=heads)])
    if cross:
        tests.extend([dict(lse=z.value.to("cuda:1")), dict(k=k.to("cuda:1"))])
    for change in tests:
        call = {**args, **change}
        storage = [q, k, v, y.buf, z.buf, call["out"], call["lse"]]
        before = [t.clone() for t in storage]
        device = torch.cuda.current_device()
        try:
            attention(**call)
        except ValueError:
            pass
        else:
            raise AssertionError("attention accepted invalid arguments")
        assert torch.cuda.current_device() == device
        for x, old in zip(storage, before):
            assert torch.equal(x.resolve_neg().contiguous().view(torch.int16),
                               old.contiguous().view(torch.int16))
    return len(tests)


def decode_attention(dtype):
    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    for p, d, n in [(1, 32, 2051), (8, 128, 2079), (17, 256, 1031),
                    (16, 64, 64), (16, 64, 128), (16, 64, 129), (16, 128, 63), (16, 256, 129)]:
        pages = (n+p-1)//p
        width = min(n-1, 1025)
        for pad in (24, 17):
            q = sample((2, 1, 4, d), dtype, pad).zero_()
            cache = sample((pages+1, p, 1, d), dtype, pad).fill_(math.nan)
            cache.view(-1, d)[:n-width].fill_(-50)
            cache.view(-1, d)[n-width:n].fill_(1)
            if p == 1:
                cache = cache.squeeze(1)
            ids = ints([list(range(pages)), [-1]*pages])
            lens = ints([n, 0])
            y = Guard(q.shape, dtype, pad)
            gold = torch.zeros_like(q)
            gold[0].fill_(1)
            ls = torch.empty((2, 4, 1), device="cuda")
            args = (q, cache, cache, y.value, ids, lens, n)
            for _ in range(10):
                y.value.fill_(math.nan)
                ls.fill_(math.nan)
                paged(*args, causal=True, lse=ls, window_left=width-1)
                y.check(gold, exact=True)
                assert (ls[0]-math.log(width)).abs().max() < 3e-4 and ls[1].isneginf().all()
            packed_pages(q[0], cache, cache, y.value[0], ints([0, 1, 1]), ids, lens, 1, n,
                         causal=True, lse=ls[0], window_left=width-1)
            y.check(gold, exact=True)
            for bad, error in [(True, TypeError), (p*pages+1, ValueError)]:
                try:
                    paged(*args[:-1], bad)
                except error:
                    y.check(gold, exact=True)
                else:
                    raise AssertionError("invalid decode bound accepted")
    print("PASS decode", dtype, "masked KV, dense and packed")


def import_order():
    import subprocess
    import sys

    check = """
q = torch.zeros((1, 1, 2, 32), dtype=torch.float16, device='cuda')
x = q[:, :, :1].contiguous()
t = torch.zeros((1, 1), device='cuda', dtype=torch.int32)
fn = tk_ops.dispatch_attention_paged
del tk_ops._handles
fn(q, x, x, torch.empty_like(q), t, t[0]+1, 1)
torch.cuda.synchronize()
"""
    for init in ("import tk_ops, sys\nassert 'torch' not in sys.modules\nimport torch",
                 "import torch, tk_ops"):
        subprocess.run([sys.executable, "-c", init + check], check=True)
    print("PASS import order and interpreter shutdown")


def paged_attention(dtype, cross):
    def ints(a):
        return torch.tensor(a, device="cuda", dtype=torch.int32)

    b, n, h, d = 2, 3, 4, 128
    q = sample((b, n, h, d), dtype, 24)
    cache = sample((129, 16, 1, d), dtype, 24)
    table = ints([list(range(128)) + [-1, -1], [0] + list(range(128, 2, -1)) + [-1, -1, -1]])[:, :128]
    lengths = ints([2048, 2031])
    lse = torch.empty((b, h, n), device="cuda")
    out = Guard(q.shape, dtype, 24)
    for left in (31, -1):
        paged(q, cache, cache, out.value, table, lengths, 2048, True, lse=lse, window_left=left)
        gold = out.value.clone()
        saved = lse.clone()
        for _ in range(10):
            out.value.fill_(math.nan)
            lse.fill_(math.nan)
            paged(q, cache, cache, out.value, table, lengths, 2048, True,
                  lse=lse.unsqueeze(2), window_left=left)
            out.check(gold, exact=True)
            assert torch.equal(saved.view(torch.int32), lse.view(torch.int32))
        for i, count in enumerate((2048, 2031)):
            rows = cache[table[i, :(count+15)//16].long()].flatten(0, 1)[:count, 0].float()
            score = q[i].float().transpose(0, 1) @ rows.T / math.sqrt(d)
            delta = torch.arange(count, device="cuda") - torch.arange(n, device="cuda")[:, None] - count + n
            score.masked_fill_((delta > 0) | ((left >= 0) & (delta < -left)), -math.inf)
            ref = (score.softmax(-1) @ rows).transpose(0, 1)
            assert (out.value[i].float()-ref).norm() < (0.009 if dtype == torch.bfloat16 else 0.002)*ref.norm()
            torch.testing.assert_close(lse[i], score.logsumexp(-1), atol=3e-4, rtol=0)

    tokens = sample((6, 1, d), dtype, 17)
    x = sample((6, h, d), dtype, 17)
    y = Guard(x.shape, dtype, 17)
    cq = ints([0, 0, 3, 6])
    packed_pages(x, tokens, tokens, y.value, cq, ints([[-1], [2], [2147483647]]), ints([0, 1, 0]), 3, 1)
    gold = torch.zeros_like(x)
    gold[:3] = tokens[2]
    y.check(gold, exact=True)
    paged(q, tokens[:0], tokens[:0], out.value, table[:, :0], ints([0, 0]), 0, lse=lse)
    assert (out.value == 0).all() and lse.isneginf().all()

    def reject(args, kw, error=ValueError):
        try:
            paged(*args, **kw)
        except error:
            assert (out.value == 0).all() and lse.isneginf().all()
            return
        raise AssertionError("invalid page metadata accepted")

    base = [q, cache, cache, out.value, table, lengths, 2048]
    for i, bad in [(4, table.long()), (4, table[:, ::2]), (4, table[:1].expand_as(table)),
                   (4, table[:, :-1]), (4, table._neg_view()), (5, lengths.long()),
                   (5, lengths[:1]), (5, lengths._neg_view()), (6, -1), (1, tokens)]:
        args = base.copy()
        args[i] = bad
        reject(args, {})
    reject(base, {"lse": lse.view(h, -1)})
    reject(base[:-1] + [True], {}, TypeError)
    for name in ("window_left", "window_right"):
        reject(base, {name: True}, TypeError)
    if cross:
        reject(base[:5] + [lengths.to("cuda:1"), 2048], {})
    print("PASS paged", dtype, "repeat=10")


def repeat(dtype):
    # Independently offset the outputs to exercise dispatch on mixed alignment.
    x = sample((1, 3, 17, 2048), dtype, 24)
    r = sample(x.shape, dtype, 24)
    w = sample((2048,), dtype, 24)
    c = sample((17, 64), dtype, 24)
    small = x[..., :128].contiguous()
    outs = [Guard(t.shape, dtype, 17) for t in (small, x, x, x, x)]
    first = []
    for iteration in range(10):
        a, b, d, e, f = [g.value.fill_(float("nan")) for g in outs]
        rope(small, c, c, a)
        softmax(x, b)
        rms(x, w, d, residual=r)
        layer(x, w, w, e, residual=r, out_resid=f)
        if iteration == 0:
            first = [g.value.clone() for g in outs]
            assert all(t.isfinite().all() for t in first)
        for g, ref in zip(outs, first):
            g.check(ref, exact=True)


def streams(cross):
    # Keep two non-default streams active on each device. Call from device 0
    # even for tensors on device 1 and retain all buffers until completion.
    saved = [torch.cuda.current_stream(i) for i in range(1 + cross)]
    pending = []
    try:
        for j in range(2):
            for i in range(1 + cross):
                st = torch.cuda.Stream(device=i)
                torch.cuda.set_stream(st)
                with torch.cuda.device(i):
                    t = torch.float16 if j else torch.bfloat16
                    x, r = [sample((1, 2, 33, 128), t, 0) for _ in range(2)]
                    w = sample((128,), t, 0)
                    c = sample((33, 64), t, 0)
                    y = [torch.empty_like(x) for _ in range(5)]
                torch.cuda.set_device(0)
                rope(x, c, c, y[0])
                softmax(x, y[1])
                rms(x, w, y[2], residual=r)
                layer(x, w, w, y[3])
                attention(x, x, r, y[4])
                assert torch.cuda.current_device() == 0 and torch.cuda.current_stream(i) == st
                if i:
                    try:
                        rms(x, w, y[2], -1)
                    except ValueError:
                        assert torch.cuda.current_device() == 0
                    else:
                        raise AssertionError("invalid eps")
                pending.append((st, x, r, w, c, y))
        for st, x, r, w, c, y in pending:
            st.synchronize()
            l, h = x.float().chunk(2, -1)
            refs = [torch.cat(((l-h)*c.float(), (h+l)*c.float()), -1),
                    torch.softmax(x.float(), -1),
                    F.rms_norm((x+r).float(), (128,), w.float(), 1e-5),
                    F.layer_norm(x.float(), (128,), w.float(), w.float(), 1e-5)]
            refs.append(attention_ref(x, x, r)[0])
            for actual, ref in zip(y, refs):
                if actual is y[4]:
                    assert (actual.float()-ref).norm() <= 0.009 * ref.norm()
                    continue
                torch.testing.assert_close(actual, ref.to(x.dtype), rtol=0.016, atol=0.001)
    finally:
        for st in saved:
            torch.cuda.set_stream(st)
        torch.cuda.set_device(0)
    return len(pending)



def ocp_attention(multi):
    import tk_ops
    ops = [getattr(tk_ops, "dispatch_attention" + suffix + "_fp8")
           for suffix in ("", "_varlen", "_paged", "_paged_varlen")]
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        for op in ops:
            try:
                op()
            except ValueError as exc:
                assert "requires gfx938" in str(exc)
                continue
            raise AssertionError("unsupported architecture accepted")
        print("PASS FP8 attention target rejection")
        return
    fn = ops[0]
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    unit = torch.ones(1, device="cuda")
    q = torch.zeros(2, 4, 4, 64, device="cuda").to(e4)
    k = torch.zeros(2, 1024, 1, 64, device="cuda").to(e5)
    v = torch.ones_like(k.float()).to(e4)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty(2, 4, 4, device="cuda")
    scales = dict(q_scale=unit, k_scale=unit, v_scale=unit)
    fn(q, k, v, out, lse=lse, **scales)
    torch.testing.assert_close(lse, torch.full_like(lse, math.log(1024)))
    assert (out == 1).all()
    fp = torch.empty_like(q)
    fn(q, k, v, fp, out_scale=unit * 0.5, **scales)
    assert (fp.float() == 2).all()
    bad = [dict(q_scale=None), dict(v_scale=unit.half()), dict(k_scale=unit.expand(2)),
           dict(q_scale=unit.expand(4)), dict(lse=lse.view(4, 8)), dict(out_scale=unit),
           dict(window_left=True), dict(causal_offset=False), dict(lse=out.view(torch.float32).flatten()[:32].view_as(lse))]
    if multi:
        bad.append(dict(k_scale=unit.to("cuda:1")))
    calls = [lambda extra=extra: fn(q, k, v, out, **(scales | extra)) for extra in bad]
    calls += [lambda: fn(q, k, v, fp, **scales),
              lambda: fn(q.view(torch.float8_e4m3fnuz), k, v, out, **scales),
              lambda: fn(q.view(torch.float8_e5m2fnuz), k, v, out, **scales),
              lambda: fn(q[:, ::2], k, v, out, **scales)]
    for call in calls:
        try:
            call()
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid FP8 call accepted")
    assert (out == 1).all()
    print("PASS FP8 attention rejected", len(calls))


if __name__ == "__main__":
    import_order()
    torch.manual_seed(17)
    torch.cuda.set_device(0)
    multi = torch.cuda.device_count() >= 2
    ocp_attention(multi)
    for dt in (torch.float16, torch.bfloat16):
        windows(dt, multi)
        paged_attention(dt, multi)
        decode_attention(dt)
        print("PASS long attention", dt, long_attention(dt))
        repeat(dt)
        print("PASS attention", dt, sum(attentions(dt, p) for p in (24, 17)),
              "repeat=10 rejected", reject_attention(dt, multi))
        counts = [sum(fn(dt, pad) for pad in (24, 17))
                  for fn in (rotations, probabilities, normalization)]
        print("PASS", dt, "repeat=10 rotary softmax norm", counts, "rejected", invalid(dt, multi))
    print("PASS ops streams", streams(multi), "multi_device", multi)
    if multi:
        concurrent_attention()
