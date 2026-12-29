# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
import tk_train as C
import training as train
from decoder import composed_decoder, decoder

bf, hf = torch.bfloat16, torch.float16
e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
device = "cuda"


def random(shape, dtype, pad=0):
    return torch.randn(torch.Size(shape).numel() + pad, dtype=dtype, device=device)[pad:].view(shape)


def relative(actual, expected):
    return float((actual.detach().double() - expected.detach()).norm() / expected.detach().norm().clamp_min(1e-12))


class Audit(TorchDispatchMode):
    allowed = {"empty", "view", "detach"}

    def __init__(self):
        super().__init__()
        self.seen = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        assert name.startswith("aten::") and name[6:] in self.allowed, name
        self.seen.add(name)
        return func(*args, **(kwargs or {}))


def inputs(dtype, seq=17, vocab=32000, width=128):
    shapes = [(seq, width), (width,), (width, width), (width//2, width), (width//2, width),
              (width, width), (width,), (4*width, width), (width, 2*width), (width,), (vocab, width)]
    p = []
    for j, shape in enumerate(shapes):
        a = random(shape, dtype)
        if len(shape) == 1:
            a.fill_(1)
        elif j:
            a.mul_(.55 / shape[1]**.5)
        p.append(a.requires_grad_())
    freq = torch.arange(seq, device=device)[:, None] * (10000. ** (-torch.arange(32, device=device)/32))
    tables = [f.to(dtype).repeat_interleave(h, 0) for h in (width//64, width//128)
              for f in (freq.cos(), freq.sin())]
    targets = torch.randint(vocab, (seq,), device=device)
    targets[-1] = -100
    return p, tables, targets


def reference(p, tables, ids, act="silu"):
    def norm(x, w):
        return F.rms_norm(x, (x.shape[-1],), w, eps=1e-5)

    def rotate(x, c, s):
        a, b = x.view(-1, 64).chunk(2, -1)
        return torch.cat((a*c - b*s, a*s + b*c), -1).view_as(x)

    x, n, wq, wk, wv, wo, ff, pair, down, end, head = p
    t = norm(x, n)
    q = rotate(F.linear(t, wq), *tables[:2])
    k = rotate(F.linear(t, wk), *tables[2:])
    q, k, v = (u.view(1, x.shape[0], -1, 64).transpose(1, 2) for u in (q, k, F.linear(t, wv)))
    y = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                                       is_causal=True)
    r = x + F.linear(y.transpose(1, 2).reshape_as(x), wo)
    a, b = F.linear(norm(r, ff), pair).chunk(2, -1)
    gated = (F.silu(a) if act == "silu" else F.gelu(a, approximate=act)) * b
    result = norm(r + F.linear(gated, down), end)
    return F.cross_entropy(F.linear(result, head), ids)


def closure(dtype, act, fp8=False):
    params, tables, ids = inputs(dtype)
    ref = [x.detach().double().requires_grad_() for x in params]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = reference(ref, [x.double() for x in tables], ids, act)
    gold = torch.autograd.grad(expected, ref)
    scale = torch.ones((), device=device)
    if not fp8:
        modular = composed_decoder(params, tables, ids, act)
        baseline = torch.autograd.grad(modular, params, scale)
    seen = Audit()
    losses = []
    for step in range(4):
        with seen:
            value = decoder(params, tables, ids, act, fp8)
            grads = torch.autograd.grad(value, params, scale)
        losses.append(value.item())
        if not step:
            if not fp8:
                for actual, prior in zip((value, *grads), (modular, *baseline)):
                    assert torch.equal(actual.detach().reshape(-1).view(torch.uint8),
                                       prior.detach().reshape(-1).view(torch.uint8))
            errors = [relative(x, g) for x, g in zip(grads, gold)]
            print("decoder", dtype, act, fp8, "reference", expected.item(), "grad L2", errors, flush=True)
            assert abs(losses[0] - expected.item()) < (.15 if fp8 else .03)
            assert max(errors) < (.23 if fp8 else .022 if dtype == bf else .004)
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(g, alpha=-.09)
    print("losses", losses, "dispatch", sorted(seen.seen), flush=True)
    assert all(b < a for a, b in zip(losses, losses[1:]))


def rejects(fn):
    try:
        fn()
    except (ValueError, RuntimeError, TypeError):
        return
    raise AssertionError("accepted an invalid contract")


def matrices(dtype):
    for op in ("NT", "NN", "TN", "TT"):
        for m, n, k in ((67, 89, 179), (32, 48, 4096)):
            ta, tb = op[0] == "T", op[1] == "T"
            a = random((2, k*m + 21), dtype)[:, 17:17+k*m].view(2, *((k, m) if ta else (m, k)))
            b = random((1, *((n, k) if tb else (k, n))), dtype, 17)
            u = a.detach().requires_grad_()
            v = b.detach().requires_grad_()
            out = train.bmm(u, v, op)
            p, q = (x.double().requires_grad_() for x in (a, b))
            ref = (p.mT if ta else p) @ (q.mT if tb else q)
            dy = random(ref.shape, dtype)
            for x, y in zip((out, *torch.autograd.grad(out, (u, v), dy)),
                            (ref, *torch.autograd.grad(ref, (p, q), dy.double()))):
                assert relative(x, y) < (.007 if dtype == bf else .0015)
            base = torch.full((2, m*n+35), -77., device=device)
            z = base[:, 17:17+m*n].view(2, m, n)
            C.bmm(a, b.expand(2, -1, -1), z, op)
            assert relative(z, ref) < .0001
            assert (base[:, :17] == -77).all() and (base[:, -18:] == -77).all()
            rejects(lambda: C.bmm(a, b.expand(2, -1, -1), z[:1].expand_as(z), op))
    for op in ("NT", "NN", "TN", "TT"):
        a, b = (random((10, 512, 512), dtype) for _ in range(2))
        y = torch.empty_like(a, dtype=torch.float32)
        C.bmm(a, b, y, op)
        ref = (a.mT if op[0] == "T" else a).float() @ (b.mT if op[1] == "T" else b).float()
        assert relative(y, ref) < .0001
    a = random((33, 256), dtype).requires_grad_()
    w = random((128, 256), dtype).requires_grad_()
    bias = random((128,), dtype).requires_grad_()
    y = train.linear(a, w, bias)
    assert relative(y, F.linear(a.double(), w.double(), bias.double())) < .006
    assert (torch.autograd.grad(y.sum(), bias)[0] == 33).all()


def activations(dtype):
    for d in (31, 256):
        for packed in (True, False):
            for act in ("silu", "none", "tanh"):
                u = random((7, 2*d if packed else d), dtype, 17 if d == 31 else 0)
                v = None if packed else random(u.shape, dtype)
                u[0, :8] = torch.tensor([-100, 100, -1e4, 1e4, -0., 0., -float("inf"), float("inf")],
                                        dtype=dtype, device=device)
                if dtype == bf:
                    u[0, 8:10] = torch.tensor([-1e30, 1e30], device=device)
                inputs = [x.requires_grad_() for x in (u, v) if x is not None]
                z = train.swiglu(u, v) if act == "silu" else train.geglu(u, v, act)
                assert not z.isnan().any()
                grad = torch.autograd.grad(z, inputs, torch.ones_like(z))
                assert not any(g.isnan().any() for g in grad)
                inp = [t[1:].detach().double().requires_grad_() for t in inputs]
                a, b = inp[0].chunk(2, -1) if packed else inp
                gold = (F.silu(a) if act == "silu" else F.gelu(a, approximate=act)) * b
                for x, y in zip((z, *grad), (gold, *torch.autograd.grad(gold.sum(), inp))):
                    assert relative(x[1:], y) < (.004 if dtype == bf else .001)


def masked(dtype):
    for n in (71, 128, 65536):
        ids = torch.tensor([0, n-1, 1, -100], device=device)
        for eps in (0., .125):
            for z in (0., .25):
                a = torch.full((4, n), -torch.inf, device=device, dtype=dtype)
                a[:2, 0] = 2.
                loss = torch.empty(4, device=device)
                lse = torch.empty_like(loss)
                C.cross_entropy(a, ids, loss, lse, -100, eps, z)
                assert lse.tolist() == [2., 2., -torch.inf, -torch.inf]
                assert loss.tolist() == [torch.inf if eps else 4*z, torch.inf, torch.inf, 0.]
                C.cross_entropy_backward(torch.ones_like(loss), a, ids, lse, a, -100, eps, z)
                ref = torch.zeros_like(a, dtype=torch.float32)
                ref[:2, 0] = 1 + 4*z
                ref[:3] -= eps/n
                ref[torch.arange(3, device=device), ids[:3]] -= 1-eps
                torch.testing.assert_close(a, ref.to(dtype), rtol=0, atol=0)


def entropy(dtype):
    masked(dtype)
    for n in (1, 71, 4096, 262144):
        for index in (torch.int32, torch.int64):
            ids = torch.tensor([0, n-1, -100, -5, n+4], device=device, dtype=index)
            a = random((5, n+35), dtype)
            x = a[:, 17:17+n].requires_grad_()
            ref = x.detach().double().requires_grad_()
            y = F.cross_entropy(ref[:2], ids[:2].long(), label_smoothing=.13, reduction="none")
            y = y + .002*torch.logsumexp(ref[:2], -1).square()
            gold, = torch.autograd.grad(y.mean(), ref)
            loss = train.cross_entropy(x, ids, "mean", -100, .13, .002)
            dx, = torch.autograd.grad(loss, x)
            torch.testing.assert_close(loss.double(), y.mean(), atol=3e-5, rtol=2e-5)
            assert relative(dx, gold) < (.006 if dtype == bf else .002 if dtype == hf else .0002)
            s = torch.empty(5, device=device)
            l = torch.empty_like(s)
            C.cross_entropy(x, ids, l, s, -100, .13, .002)
            assert not l[2:].count_nonzero()
            rejects(lambda: C.cross_entropy_backward(l, x, ids, s, a[:, 18:n+18]))
            before = a.clone()
            g = torch.full_like(s, .5)
            C.cross_entropy_backward(g, x, ids, s, x, -100, .13, .002)
            assert torch.equal(dx, x) and not x[2:].count_nonzero()
            assert torch.equal(a[:, :17], before[:, :17]) and torch.equal(a[:, -18:], before[:, -18:])
    rejects(lambda: C.cross_entropy(x, ids, l, l))
    rejects(lambda: C.cross_entropy(x, ids, l, s, label_smoothing=1.))


def fp8():
    for dtype in (bf, hf):
        for fmt in (e4, e5):
            for m, n, pad in ((128, 256, 0), (139, 271, 17)):
                a = random((m, n), dtype, pad)
                a[0].zero_()
                a[1, :2] = torch.tensor([float("inf"), -float("inf")], device=device)
                cap = torch.finfo(fmt).max
                for group, known in (("B128", None), ("T", None), ("T", torch.ones(1, device=device))):
                    y, yt, s, st = train.quantize(a, fmt, group, known)
                    for v, o, z in ((a.float(), y, s), (a.T.float(), yt, st)):
                        mag = torch.where(v.isfinite(), v.abs(), 0.)
                        if group == "B128":
                            peak = F.pad(mag, (0, -v.shape[-1] % 128)).view(v.shape[0], -1, 128).amax(-1)
                        else:
                            peak = mag.max().reshape(1)
                        expected = torch.where(peak > 0, peak/cap, 1.) if known is None else known
                        torch.testing.assert_close(z, expected)
                        divisor = z.repeat_interleave(128, 1)[:, :v.shape[1]] if z.ndim == 2 else z
                        ref = (v/divisor).clamp(-cap, cap).to(fmt)
                        assert torch.equal(o.view(torch.uint8), ref.view(torch.uint8))
        a = random((67, 145), dtype).requires_grad_()
        b = random((133, 145), dtype).requires_grad_()
        for mode in ("T", "B128"):
            y = train.fp8_linear(a, b, mode)
            g = random(y.shape, dtype)
            da, db = torch.autograd.grad(y, (a, b), g)
            for x, ref in ((y, a.float() @ b.T.float()), (da, g.float() @ b.float()),
                           (db, g.T.float() @ a.float())):
                assert relative(x, ref) < .085
    rejects(lambda: train.quantize(a, torch.float8_e4m3fnuz))


if __name__ == "__main__":
    torch.manual_seed(123)
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (bf, hf):
            matrices(dtype)
            activations(dtype)
            entropy(dtype)
        entropy(torch.float32)
        if torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
            fp8()
            closure(bf, "none", True)
            closure(bf, "silu", "B128")
        else:
            rejects(lambda: train.quantize(random((3, 5), bf), e4))
        closure(bf, "silu")
        closure(hf, "tanh")
    torch.cuda.synchronize()
    print("PASS training, backward and decoder")
