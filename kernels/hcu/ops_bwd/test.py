# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Public backward entry points. Compare against gradients at the saved forward state."""
import torch
import tk_ops_bwd as bwd


def check(actual, expected):
    if actual.dtype == torch.float32:
        tol = 1e-5
    else:
        tol = .006 if actual.dtype == torch.bfloat16 else .001
    err = (actual.double() - expected).norm()
    assert err <= tol * expected.norm() + 2e-5 * expected.numel() ** .5


def run(dtype, rows, d, pad):
    guards = []

    def make(shape, output=False, dt=dtype):
        n = shape.numel()
        base = torch.full((n + pad + 32,), -123., dtype=dt, device="cuda")
        v = base[16 + pad:16 + pad + n].view(shape)
        guards.append((base, 16 + pad, n))
        return v.fill_(torch.nan) if output else v.normal_()

    shape = torch.Size([1, rows, d])
    x, dy, res = (make(shape) for _ in range(3))
    dx, dr = make(shape, True), make(shape, True)
    vec = torch.Size([d])
    w = make(vec)
    if d <= 256:
        for h in (d // 2, d // 2 - 3):
            c, s = (make(torch.Size([rows + 1, h])) for _ in range(2))
            bwd.rotary_backward(dy.unsqueeze(0), c, s, dx.unsqueeze(0))
            a, b = dy.double()[..., :h], dy.double()[..., h:2*h]
            cs, sn = c[:rows].double(), s[:rows].double()
            check(dx, torch.cat((a*cs + b*sn, b*cs - a*sn, dy[..., 2*h:].double()), -1))
            assert torch.equal(dx[..., 2*h:], dy[..., 2*h:])
    if d <= 4096:
        y = make(shape)
        y.copy_(x.softmax(-1))
        bwd.softmax_backward(dy, y, dx)
        z = dy.double()
        p = y.double()
        check(dx, p * (z - (z*p).sum(-1, True)))
        y[:, 0].fill_(torch.nan)
        bwd.softmax_backward(dy, y, dx)
        assert dx[:, 0].isnan().all()
    for layer in (False, True):
        fn = bwd.layernorm_backward if layer else bwd.rmsnorm_backward
        u = (x.float() + res.float()).to(dtype).double().requires_grad_()
        weight = w.double().requires_grad_()
        bias = torch.zeros_like(weight, requires_grad=True)
        z = u - u.mean(-1, True) if layer else u
        inv = torch.rsqrt(z.square().mean(-1, True) + 1e-5)
        (z * inv * weight + bias).backward(dy.double())
        for saved in (False, True):
            dw = make(vec, True, torch.float32 if saved else dtype)
            args = dict(residual=res, d_residual=dr, dw=dw)
            if layer:
                db = make(vec, True, dtype if saved else torch.float32)
                args.update(db=db)
            if saved:
                args.update(rstd=inv.detach().float().view(1, rows))
                if layer:
                    args.update(mean=u.detach().float().mean(-1).view(-1))
            dx.fill_(torch.nan)
            fn(dy, x, w, dx, **args)
            check(dx, u.grad)
            check(dw, weight.grad)
            if layer:
                check(db, bias.grad)
            assert torch.equal(dr.view(torch.int16), dx.view(torch.int16))
            ref = dx.clone()
            args.pop("residual")
            fn(dy, u.detach().to(dtype), w, dx, **args)
            assert torch.equal(dx, ref)
    for buf, lo, n in guards:
        assert (buf[:lo] == -123).all() and (buf[lo+n:] == -123).all()


def reject(dtype):
    x = torch.randn(17, 128, dtype=dtype, device="cuda")
    w, out = x[0], torch.full_like(x, -123.)
    v = torch.ones(128, device="cuda")
    mu = torch.ones(17, device="cuda")
    ln = bwd.layernorm_backward
    tests = [
        lambda: bwd.softmax_backward(x, x, x),
        lambda: bwd.softmax_backward(x, x.t(), out),
        lambda: bwd.softmax_backward(x, x.float(), out),
        lambda: bwd.softmax_backward(x, x._neg_view(), out),
        lambda: bwd.softmax_backward(x, x.cpu(), out),
        lambda: bwd.rotary_backward(x, w, w, out),
        lambda: ln(x, x, w, out, mean=mu),
        lambda: ln(x, x, w, out, rstd=mu),
        lambda: ln(x, x, w, out, mean=mu, rstd=mu.to(dtype)),
        lambda: ln(x, x, w, out, dw=v, db=v),
        lambda: ln(x, x, w, out, db=w),
        lambda: ln(x, x, w, out, dw=out[0]),
        lambda: ln(x, x, w, out, d_residual=out),
        lambda: ln(x, x, w, out, residual=v),
        lambda: ln(x, x, w, out, dw=v[:64]),
        lambda: ln(x, x, w, out, mean=v[:17], rstd=mu, dw=v),
        lambda: bwd.rmsnorm_backward(x, x, w, out, rstd=v),
    ]
    tests.extend(lambda z=z: ln(x, x, w, out, eps=z)
                 for z in (True, False, -1., 0., float("nan"), float("inf")))
    for call in tests:
        try:
            call()
        except (TypeError, ValueError, RuntimeError):
            assert (out == -123).all()
        else:
            raise AssertionError("accepted invalid argument")
    return len(tests)


def attention_checks(dtype):
    device = "cuda"
    for dim in (32, 64, 128, 256):
        def random(shape):
            return torch.randn(shape, dtype=dtype, device=device) * .4

        dy, q = (random((2, 33, 4, dim)) for _ in range(2))
        k, v = (random((2, 17, 2, dim)) for _ in range(2))
        dq, dk, dv = (torch.full_like(x, torch.nan) for x in (q, k, v))
        # The first rows have no legal keys, the next has exactly one.
        a, b, c = (x.double().requires_grad_() for x in (q, k, v))
        def kv(x):
            return x.transpose(1, 2).repeat_interleave(2, dim=1)
        score = (a.transpose(1, 2) @ kv(b).transpose(-1, -2)) * .125
        diag = torch.arange(17, device=device)[None, :] - torch.arange(33, device=device)[:, None]
        score = score.masked_fill((diag < -17) | (diag > -3), -torch.inf)
        lse = score.logsumexp(-1).float()
        prob = score.masked_fill(~lse.isfinite().unsqueeze(-1), 0.).softmax(-1)
        out = (prob.masked_fill(~score.isfinite(), 0.) @ kv(c)).transpose(1, 2)
        gold = torch.autograd.grad(out, (a, b, c), dy.double())
        args = [dy, q, k, v, out.to(dtype).contiguous(), lse, dq, dk, dv]
        bwd.attention_backward(*args, True, -3, .125, window_left=14)
        for actual, ref in zip((dq, dk, dv), gold):
            check(actual, ref)
        assert not dq[:, :4].count_nonzero()
        x = q.flatten(0, 1)
        grad = dq.flatten(0, 1)
        grad.fill_(torch.nan)
        empty = k.new_empty((0, 2, dim))
        cq = torch.tensor([0, 0, 66], device=device, dtype=torch.int32)
        ck = torch.zeros_like(cq)
        saved = lse.new_full((4, 66), -torch.inf)
        packed = [x, x, empty, empty, torch.zeros_like(x), saved, grad, empty, empty, cq, ck, 66, 0]
        bwd.attention_varlen_backward(*packed)
        assert not grad.count_nonzero()
        # Split-Q must not touch unused capacity, including after an empty segment.
        cache = k.flatten(0, 1)
        key, value = (torch.full_like(cache, -123.) for _ in range(2))
        grad.fill_(-123.)
        short = torch.tensor([0, 1, 1], device=device, dtype=torch.int32)
        bwd.attention_varlen_backward(x, x, cache, cache, x, saved, grad, key, value,
                                      short, short, 1, 1)
        for dst in (grad, key, value):
            assert not dst[0].count_nonzero() and (dst[1:] == -123).all()
    bad = [
        lambda: bwd.attention_backward(*args, causal_offset=1),
        lambda: bwd.attention_backward(*args, window_left=True),
        lambda: bwd.attention_backward(*args, scale=float("inf")),
        lambda: bwd.attention_backward(*args[:5], saved, *args[6:]),
        lambda: bwd.attention_backward(*args[:8], dk),
        lambda: bwd.attention_backward(*args[:6], dy, dk, dv),
        lambda: bwd.attention_varlen_backward(*packed[:-1], False),
        lambda: bwd.attention_varlen_backward(*packed[:9], cq.long(), *packed[10:]),
    ]
    for call in bad:
        try:
            call()
        except (TypeError, ValueError, RuntimeError):
            continue
        raise AssertionError("accepted invalid attention gradient argument")
    print("PASS", dtype, "attention gradients, rejects", len(bad))


if __name__ == "__main__":
    torch.manual_seed(74)
    with torch.cuda.stream(torch.cuda.Stream()):
        for typ in (torch.bfloat16, torch.float16):
            attention_checks(typ)
            for offset in (0, 9):
                for width in (16, 128, 256, 304, 1024, 1536, 3072, 3584, 4096, 5120, 8192):
                    run(typ, 129, width, offset)
                run(typ, 1, 128, offset)
            print("PASS", typ, "backward shapes=24 rejected=", reject(typ))
