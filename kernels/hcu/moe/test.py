# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Reference and public contract checks. Run from make check."""
import math
import torch
import tk_moe as moe

BF, HF, F, I = torch.bfloat16, torch.float16, torch.float32, torch.int8
A, B = torch.float8_e4m3fn, torch.float8_e5m2
new = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"


def empty(shape, dtype, offset=0):
    x = torch.empty(math.prod(shape) + offset + 23, device="cuda", dtype=dtype)
    x.view(torch.uint8).fill_(39)
    return x[offset:offset + math.prod(shape)].view(shape)


def sentinels(x):
    z = torch.empty(0, dtype=torch.uint8, device=x.device).set_(x.untyped_storage())
    left = x.storage_offset() * x.element_size()
    end = left + x.numel() * x.element_size()
    assert (z[:left] == 39).all() and (z[end:] == 39).all()


def ints(vals):
    return torch.tensor(vals, device="cuda", dtype=torch.int32)


def reject(fn):
    try:
        fn()
    except (RuntimeError, ValueError, TypeError, OverflowError):
        return
    raise AssertionError("missing rejection")


def relative(y, ref):
    return float((ref - y.float()).norm() / ref.norm().clamp_min(1e-8))


def scores(t, e, k, dt, sigmoid, norm, off=17, biased=True):
    x = empty((t, e), dt, off)
    x.copy_(torch.randn_like(x.float()))
    x[0].zero_()
    i = empty((t, k), torch.int32, off)
    v = empty((t, k), F, off)
    bias = (torch.arange(e, device="cuda") % 3).float() / 8 if sigmoid and biased else None
    mode = "sigmoid" if sigmoid else "softmax"
    s = x.float().sigmoid() if sigmoid else x.float().softmax(-1)
    h = x.float() if bias is None else s + bias
    want = h.argsort(dim=-1, descending=True, stable=True)[:, :k]
    w = s.gather(1, want)
    if norm:
        w /= w.sum(-1, True)
    for _ in range(2):
        moe.topk(x, i, v, mode=mode, bias=bias, renormalize=norm, routed_scaling_factor=1.25)
        assert torch.equal(i.long(), want), (e, k, dt, mode, i[0], want[0])
        torch.testing.assert_close(v, w * 1.25, atol=3e-7, rtol=3e-6)
    sentinels(i)
    sentinels(v)


def shuffle(dt, d, off):
    t, e, k = 137, 71, 5
    ids = empty((t, k), torch.int32, off)
    ids.random_(-1, e + 2)
    ids[:4] = ints([[1, 1, -1, e, 0]] * 4)
    x = empty((t, d), dt, off)
    x.copy_(torch.randn(t, d, device="cuda").mul_(4).to(dt))
    y = empty((t*k + 7, d), dt, off)
    o = empty((e + 1,), torch.int32, off)
    r = empty((t, k), torch.int32, off)
    u = ids.flatten().long()
    live = (u >= 0) & (u < e)
    idx = live.nonzero().flatten()
    pos = idx[u[idx].argsort(stable=True)]
    inv = torch.full_like(u, -1)
    inv[pos] = torch.arange(pos.numel(), device="cuda")
    cnt = u[idx].bincount(minlength=e).cumsum(0)
    for _ in range(2):
        moe.permute(x, ids, y, o, r)
        assert int(o[0]) == 0 and torch.equal(o[1:].long(), cnt)
        assert torch.equal(r.flatten().long(), inv)
        assert torch.equal(y[:len(pos)].view(torch.uint8), x.view(torch.uint8)[pos // k])
        assert (y[len(pos):].view(torch.uint8) == 39).all()
    for a in (o, y, r):
        sentinels(a)
    if dt in (HF, BF):
        out = empty((t, d), dt, off)
        v = empty((t, k), F, off).normal_()
        r[0, 0] = len(y)
        ref = torch.zeros_like(x, dtype=F)
        for j in range(k):
            valid = (r[:, j] >= 0) & (r[:, j] < len(y))
            a = y[r[:, j].clamp(0, len(y)-1)].float()
            ref.addcmul_(a, torch.where(valid, v[:, j], 0.)[:, None])
        moe.unpermute(y, r, v, out)
        torch.testing.assert_close(out, ref.to(dt), atol=0., rtol=0.)
        sentinels(out)


def product(dt, dest, mode, gate, lengths, n, k, shift=0, column=False):
    e, m = len(lengths), sum(lengths) + 11
    p, kg = 1 + int(gate), (k+127)//128
    def data(shape):
        z = empty(shape, dt, shift)
        z.copy_((torch.randn(*shape, device="cuda") * (8 if dt == I else 0.2)).to(dt))
        return z
    x, w = data((m, k)), data((e, n*p, k))
    y = empty((m, n), dest, shift)
    off = ints([0] + lengths).cumsum(0, dtype=torch.int32)
    def scale(*shape):
        return (torch.rand(*shape, device="cuda") + .125) * (.03 if dt == I else 1.)
    a = b = None
    if mode == "T":
        a, b = scale(1), scale(e)
    elif mode == "R":
        a, b = scale(m), scale(e, p*n)
    elif mode != "none":
        a = scale(kg, m).T if column else scale(m, kg)
        b = scale(e, p*((n+127)//128 if mode == "B128" else n), kg)
    start, result = 0, []
    for j, length in enumerate(lengths):
        if not length:
            continue
        sl = slice(start, start+length)
        start += length
        u, z = x[sl].float(), w[j].float()
        if mode in ("none", "T", "R"):
            val = u @ z.T
            if mode == "T":
                val = val*a[0]*b[j]
            if mode == "R":
                val = val*a[sl, None]*b[j]
        else:
            sb = b[j].reshape(p, -1, kg)
            if mode == "B128":
                sb = sb.repeat_interleave(128, dim=1)[:, :n]
            val = 0.
            for g in range(kg):
                q = slice(g*128, (g+1)*128)
                val = val + (u[:, q] @ z[:, q].T)*(a[sl, g, None]*sb[:, :, g].reshape(-1))
        if gate:
            val = torch.nn.functional.silu(val[:, :n])*val[:, n:]
        result.append(val)
    def call():
        moe.grouped_gemm(x, w, off, y, mode=mode, scale_a=a, scale_b=b, swiglu=gate)
    call()
    old = y.clone()
    call()
    assert torch.equal(y, old)
    assert (y[start:].view(torch.uint8) == 39).all()
    error = relative(y[:start], torch.cat(result)) if start else 0
    if start*n == 1 and dest == HF and torch.cat(result).abs().item() < 2**-14:
        # Relative error alone cannot handle quantization of a single subnormal.
        print("FP16 subnormal", torch.cat(result).item(), y[0, 0].item(), error)
        assert torch.equal(y[:start], torch.cat(result).to(dest))
    else:
        assert error < (.009 if dest == BF else .002), (dt, dest, mode, gate, error)
    sentinels(y)
    print("PASS product", dt, dest, mode, gate, e, m, n, k, shift, column, error)


def graph():
    # Reuse the same captured addresses for different routing and expert lengths.
    t, d, e, k = 15, 64, 6, 3
    x = torch.randn(t, d, device="cuda", dtype=BF)
    l = torch.randn(t, e, device="cuda")
    i, v = empty((t, k), torch.int32), empty((t, k), F)
    w = torch.randn(e, d, d, device="cuda", dtype=BF)
    a = empty((t*k+7, d), BF)
    z = torch.empty_like(a)
    off, mp = empty((e+1,), torch.int32), empty((t, k), torch.int32)
    out = torch.empty_like(x)
    def chain():
        moe.topk(l, i, v)
        moe.permute(x, i, a, off, mp)
        moe.grouped_gemm(a, w, off, z)
        moe.unpermute(z, mp, v, out)
    chain()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        chain()
    for j in range(3):
        l.normal_()
        if not j:
            l.zero_()
        g.replay()
        expect = torch.zeros_like(x, dtype=F)
        s = l.softmax(-1)
        ix = l.float().argsort(dim=1, descending=True, stable=True)[:, :k]
        assert torch.equal(ix, i.long())
        for a0 in range(e):
            y = (x.float() @ w[a0].float().T).to(BF)
            expect += y.float() * ((ix == a0)*s.gather(1, ix)).sum(1, True)
        assert relative(out, expect) < .009
    q = torch.cuda.CUDAGraph()
    with torch.cuda.graph(q, stream=torch.cuda.current_stream()):
        moe.grouped_gemm(a, w, off, z)
    for lengths in ([0]*e, [t*k, 0, 0, 0, 0, 0], [0, 3, 0, 7, 0, 2]):
        off.copy_(ints([0]+lengths).cumsum(0))
        z.fill_(7)
        q.replay()
        assert (z[sum(lengths):] == 7).all()
        p = 0
        for j, size in enumerate(lengths):
            if size:
                assert relative(z[p:p+size], a[p:p+size].float() @ w[j].float().T) < .009
            p += size
    print("PASS graph and dynamic prefixes")


def edges():
    for dt in (F, HF, BF):
        for e in (3, 13, 32, 37, 129, 273):
            a = empty((4, e), dt, 17)
            a.fill_(-torch.inf)
            a[:3, :3] = torch.tensor([[20., 30., 25.], [0., -300., -200.], [-0., 0., -0.]],
                                     device="cuda", dtype=dt)
            expected = ints([[1, 2, 0], [0, 2, 1], [0, 1, 2], [0, 1, 2]])
            ids, v = empty((4, 3), torch.int32, 17), empty((4, 3), F, 17)
            for mode in ("sigmoid", "softmax"):
                for norm in (True, False):
                    moe.topk(a, ids, v, mode=mode, renormalize=norm)
                    assert torch.equal(ids, expected), (dt, e, mode, norm, ids)
                    assert torch.isfinite(v).all() and (v[3] == 0).all()
                    assert torch.equal(v[1, 1:], torch.zeros_like(v[1, 1:]))
                    assert (v[2] == v[2, 0]).all()
                    if mode == "sigmoid":
                        assert (v[0] == (1./3 if norm else 1.)).all()
            for y in (a, ids, v):
                sentinels(y)
    x = torch.tensor([[-90., -100., -200.]], device="cuda")
    i, v = empty((1, 3), torch.int32), empty((1, 3), F)
    moe.topk(x, i, v, mode="sigmoid")
    assert torch.equal(i, ints([[0, 1, 2]])) and v[0, 0] > 0 and v[0, 1] > 0 and v[0, 2] == 0
    moe.topk(x, i, v, mode="sigmoid", renormalize=True)
    assert abs(v.sum().item()-1) < 1e-5
    a = torch.ones(1, 1, dtype=BF, device="cuda")
    w = torch.tensor([[[-90.], [-200.], [1.], [1.]]], device="cuda", dtype=BF)
    y = empty((1, 2), BF)
    o = ints([0, 1])
    moe.grouped_gemm(a, w, o, y, swiglu=True)
    assert y[0, 0] < 0 and y[0, 1] == 0 and y.signbit().all()
    reject(lambda: moe.topk(x, i, v, bias=x.view(-1)))
    reject(lambda: moe.topk(x, i, v, routed_scaling_factor=float("inf")))
    reject(lambda: moe.topk(x, i, v, mode="unknown"))
    reject(lambda: moe.topk(x, i, x))
    reject(lambda: moe.grouped_gemm(a, w, o, a))
    reject(lambda: moe.grouped_gemm(a, w, o, y, swiglu=True, mode="T"))
    reject(lambda: moe.grouped_gemm(a, w, o, y.float(), swiglu=True))
    reject(lambda: moe.grouped_gemm(a, w, o, y, swiglu=False))
    reject(lambda: moe.grouped_gemm(a, w, ints([0]), y, swiglu=True))
    reject(lambda: moe.grouped_gemm(a, w, o.cpu(), y, swiglu=True))
    for dt in [torch.float8_e4m3fnuz, torch.float8_e5m2fnuz] + ([] if new else [A, B]):
        reject(lambda: moe.grouped_gemm(a.to(dt), w.to(dt), o, y, mode="B128", swiglu=True,
                                       scale_a=a.float(), scale_b=w[:,:2].float().contiguous()))
    x.fill_(64.)
    moe.topk(x, i, v, mode="sigmoid")
    assert torch.equal(i, ints([[0, 1, 2]])) and (v == 1).all()
    m = ints([[9, -1, 1]])
    ids = ints([[-1, 2, 3]])
    buf = torch.full((5, 1), 7, device="cuda", dtype=BF)
    moe.permute(a, ids, buf, o, m)
    assert (buf == 7).all() and (o == 0).all() and (m == -1).all()
    moe.unpermute(buf, ints([[-1, 5, 8]]), v, a)
    assert a.item() == 0.
    print("PASS edge and rejection cases")


def main():
    torch.manual_seed(983)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        for dt in (BF, HF, F):
            for e, k in ((1, 1), (8, 2), (13, 7), (23, 21), (63, 8), (65, 65), (256, 8), (273, 7)):
                for sigmoid in (False, True):
                    scores(17, e, k, dt, sigmoid, k != 2)
                scores(19, e, k, dt, True, False, biased=False)
        del moe._handles
        scores(2, 7, 3, F, True, True)
        print("PASS routing and ties")
        for dt in [BF, HF, I] + ([A, B] if new else []):
            for d, shift in ((257, 17), (128, 0)):
                shuffle(dt, d, shift)
            cases = ["none"] if dt in [BF, HF] else ["B128"]
            if dt == I:
                cases += ["T", "R", "G128"]
            for mode in cases:
                for gate in (True, False):
                    for col in ([False, True] if mode in ("B128", "G128") else [False]):
                        for j, (lengths, n, k, off) in enumerate((
                            ([0, 1, 16, 0, 3], 131, 145, 17),
                            ([0]*193 + [1, 2, 3] + [0]*60, 13, 64, 0),
                            ([0, 130, 0, 0], 65, 256, 0),
                            ([0]*4, 1, 1, 17),
                            ([1], 1, 3, 17),
                            ([0, 1, 0, 118], 136, 192, 0),
                            ([1011, 0, 0, 1016], 640, 256, 0),
                            ([0, 3, 28, 101], 144, 192, 17),
                            ([0, 1, 0, 1], 136, 1024, 0),
                            ([0, 0, 2, 51], 1536, 1024, 0),
                            ([1, 0, 0, 53], 136, 1088, 0),
                            ([0, 31, 0, 150], 144, 1024, 0),
                            ([0, 2, 0, 3], 136, 1024, 17),
                        )):
                            out = dt if dt in (HF, BF) else (BF if j%2 else HF)
                            product(dt, out, mode, gate, lengths, n, k, off, col)
        edges()
        graph()
    torch.cuda.synchronize()
    print("PASS MoE")


if __name__ == "__main__":
    main()
