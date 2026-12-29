# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Absorbed MLA forward, with a materialized FP32 oracle on small cases."""
import math
import os
import torch
import tk_mla as mla

BF, FP = torch.bfloat16, torch.float16
E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
NEW = os.environ.get("HCU_ARCH", torch.cuda.get_device_properties(0).gcnArchName).startswith("gfx938")


def ints(x):
    return torch.as_tensor(x, dtype=torch.int32, device="cuda")


def checked(fn):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError):
        return
    raise AssertionError("invalid call accepted")


def guarded(shape, dtype, off, random=False):
    buf = torch.full((math.prod(shape)+off+13,), 3., device="cuda").to(dtype)
    y = buf[off:off+math.prod(shape)].view(*shape)
    if random:
        y.copy_(torch.randn(shape, device="cuda").to(dtype))

    def check():
        assert (buf[:off].float() == 3.).all() and (buf[-13:].float() == 3.).all()
    return y, check


def case(mode, h, nq, nk, qt, kt=None, ot=None, *, page=1, off=0, causal=False,
         left=-1, right=-1, offset=0, squeeze=False, bad=False, graph=False, separate=False):
    packed = "varlen" in mode
    paged = "paged" in mode
    fp8 = kt is not None
    kt = kt or qt
    ot = ot or (BF if fp8 else qt)
    b, tq, tk = len(nq), sum(nq), sum(nk)
    assert packed or len(set(nq)) == 1
    cq = ints([0]+nq).cumsum(0, dtype=torch.int32)
    ck = ints([0]+nk).cumsum(0, dtype=torch.int32)
    args = [cq] if packed else []
    guards = []

    def tensor(*a):
        x, check = guarded(*a)
        guards.append(check)
        return x

    shape = (tq, h) if packed else (b, nq[0], h)
    q = tensor((*shape, 576), qt, off, True)
    o = tensor((*shape, 512), ot, off)
    lshape = (h, tq) if packed else ((b, h, nq[0]) if squeeze else (b, h, 1, nq[0]))
    lse = tensor(lshape, torch.float32, off)
    single = () if squeeze else (1,)
    if paged:
        cols = (max(nk)+page-1)//page
        raw = torch.randperm(b*(cols+3), device="cuda", dtype=torch.int32).view(b, -1)
        tab = raw[:, :cols]
        if bad:
            tab[0, 0] = -1
            tab[-1, -1] = raw.numel()
        args.extend([tab, ints(nk)])
        kv = tensor((raw.numel(), page, *single, 576), kt, off, True)
    elif packed:
        args.append(ck)
        kv = tensor((tk, *single, 576), kt, off, True)
    else:
        assert len(set(nk)) == 1
        kv = tensor((b, nk[0], *single, 576), kt, off, True)
    if packed:
        args.append(max(nq))
    if paged or packed:
        args.append(max(nk))
    opts = dict(causal=causal, window_left=left, window_right=right,
                lse=lse, softmax_scale=.036)
    if not (packed or paged):
        opts["causal_offset"] = offset
    sa, sk, sv, so = 1., 1., 1., 1.
    if fp8:
        sk = sv = opts["kv_scale"] = torch.tensor([.8125], device="cuda")
        if separate:
            sv = opts["v_scale"] = torch.tensor([.625], device="cuda")
        if qt in (E4, E5):
            sa = torch.linspace(.7, 1., h, device="cuda")[:, None]
            opts["q_scale"] = sa[:, 0]
        if ot == E4:
            so = torch.linspace(.005, .02, h, device="cuda")[:, None]
            opts["out_scale"] = so[:, 0]
    op = getattr(mla, "dispatch_mla"+mode+("_fp8" if fp8 else ""))

    def call():
        op(q, kv, o, *args, **opts)
    call()
    first, logs = o.float().clone(), lse.clone()
    call()
    assert torch.equal(first, o.float()) and torch.equal(logs, lse)
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            call()
        q.zero_()
        o.zero_()
        lse.zero_()
        g.replay()
    qf = q.float().view(tq, h, 576)*sa
    kf = kv.float().reshape(-1, 576)
    scores, rows = [], []
    iq = ik = 0
    for j, (n, m) in enumerate(zip(nq, nk)):
        if paged:
            t = torch.arange(m, device="cuda")
            ix = tab[j, t//page].long()
            ok = (ix >= 0) & (ix < kv.shape[0])
            k = kf[ix.masked_fill(~ok, 0)*page+t % page]
        else:
            k = kf[ik:ik+m]
            ok = torch.ones(m, device="cuda", dtype=torch.bool)
        pos = torch.arange(n, device="cuda")[:, None]+(m-n if paged or packed else offset)
        col = torch.arange(m, device="cuda")
        mask = ok[None, :].expand(n, m)
        if left >= 0:
            mask = mask & (col >= pos-left)
        if right >= 0 or causal:
            mask = mask & (col <= pos+(0 if causal else right))
        z = ((qf[iq:iq+n] @ (k*sk).T)*.036).masked_fill(~mask[:, None], -math.inf)
        scores.append(z.logsumexp(-1))
        rows.append(z.softmax(-1).nan_to_num() @ (k[:, :512]*sv))
        iq += n
        ik += m
    ref = torch.cat(rows)
    got = o.float().view(tq, h, 512)*so
    expected = torch.cat(scores)
    actual = lse.T if packed else lse.view(b, h, -1).transpose(1, 2).reshape(tq, h)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert (got[expected.isneginf()] == 0).all()
    rel = float((got-ref).norm()/ref.norm().clamp_min(1e-15))
    assert rel < (.05 if ot == E4 else .002 if qt == FP and ot == FP else .009), rel
    for check in guards:
        check()
    print("PASS", mode or "dense", qt, kt, ot, h, nq, nk, page, off, graph, rel)


def invalid():
    q = torch.zeros((1, 2, 3, 576), device="cuda", dtype=BF)
    k = q[:, 0]
    o = torch.empty((1, 2, 3, 512), device="cuda", dtype=BF)
    run = mla.dispatch_mla
    checked(lambda: run(q, k, o, scale=math.nan))
    checked(lambda: run(q, k, o, scale=math.inf))
    checked(lambda: run(q, k, o, causal=1))
    checked(lambda: run(q, k, o, lse=o))
    checked(lambda: run(q, k, q.flatten()[:o.numel()].view_as(o)))
    checked(lambda: run(q, k.half(), o))
    checked(lambda: run(q.cpu(), k, o))
    checked(lambda: run(q, k, o, not_an_option=True))
    checked(lambda: run(q, k, o, scale=1, softmax_scale=1))
    checked(lambda: mla.dispatch_mla_varlen(k, k[0], o[0], ints([0, 2]), ints([0, 1]), 2, 1))
    checked(lambda: mla.dispatch_mla_paged(q, q, o, ints([[0]]), ints([1]), 1))
    checked(lambda: mla.dispatch_mla_paged(q, k, o, ints([[0]]), ints([4]), 4))
    s = torch.ones(1, device="cuda")
    checked(lambda: mla.dispatch_mla_fp8(q, k.to(E4), o, q_scale=s, kv_scale=s))
    checked(lambda: mla.dispatch_mla_fp8(q.to(E4), k.to(E5), o, kv_scale=s))
    checked(lambda: mla.dispatch_mla_fp8(q, k.to(E4), o.to(E4), kv_scale=s))
    checked(lambda: mla.dispatch_mla_fp8(q, k.view(torch.uint8).view(torch.float8_e4m3fnuz), o, kv_scale=s))
    if not NEW:
        for suffix in ("", "_varlen", "_paged", "_paged_varlen"):
            try:
                getattr(mla, "dispatch_mla"+suffix+"_fp8")(q, k.view(torch.uint8), o, kv_scale=s)
            except ValueError as ex:
                assert "gfx938" in str(ex)
            else:
                raise AssertionError("FP8 accepted")


def capacity(dtype, paged, cap, bound):
    h, n = 16, 512
    q = torch.zeros(cap, h, 576, dtype=dtype, device="cuda")
    out = torch.empty(cap, h, 512, dtype=dtype, device="cuda")
    lse = torch.empty(h, cap, dtype=torch.float32, device="cuda")
    kv = torch.full((3, n, 576), 2., dtype=dtype, device="cuda")
    prefix = ints([0, 1, 2])
    if paged:
        call = mla.dispatch_mla_paged_varlen
        args = (q, kv, out, prefix, ints([[0], [1]]), ints([n, n]), bound, n)
    else:
        call = mla.dispatch_mla_varlen
        args = (q, kv.flatten(0, 1), out, prefix, ints([0, n, 2*n]), bound, n)
    # Fill the previous lease before shrinking the live prefix.
    for counts in ([0, min(cap//2, bound), min(cap, 2*bound)], [0, 1, 2], [0, 0, 0]):
        prefix.copy_(ints(counts))
        out.fill_(-7)
        lse.fill_(-9)
        call(*args, lse=lse)
        end = counts[-1]
        assert (out[end:] == -7).all() and (lse[:, end:] == -9).all()
        assert (out[:end] == 2).all()
        torch.testing.assert_close(lse[:, :end], torch.full_like(lse[:, :end], math.log(n)))
    # A skipped overlong segment must never expose stale partial vectors.
    if cap == 6:
        prefix.copy_(ints([0, 5, 6]))
        call(*args, lse=lse)
        assert (out[:5] == 0).all() and torch.isneginf(lse[:, :5]).all()
        assert (out[5] == 2).all()
    print("PASS capacity", dtype, paged, cap, bound)


def extremes():
    for h, n in ((1, 2), (16, 16), (32, 512)):
        q = torch.zeros(1, 1, h, 576, device="cuda", dtype=BF)
        q[..., 512] = 1024.
        kv = torch.zeros(1, n, 576, device="cuda", dtype=BF)
        y = torch.empty(1, 1, h, 512, dtype=BF, device="cuda")
        lse = torch.empty(1, h, 1, device="cuda")
        for scale in (90./1048576, 1.e34):
            kv.zero_()
            kv[..., 512] = -1024.
            mla.dispatch_mla(q, kv, y, scale=scale, lse=lse)
            assert (y == 0).all()
            z = -90.+math.log(n) if scale < 1 else -math.inf
            torch.testing.assert_close(lse, torch.full_like(lse, z), rtol=0, atol=2e-5)
            kv[:, -1, 512] = 0.
            kv[:, -1, :512] = 3.
            mla.dispatch_mla(q, kv, y, scale=scale, lse=lse)
            assert (y == 3).all() and (lse == 0).all()
            mla.dispatch_mla(q, kv, y, scale=scale, causal=True, causal_offset=-1, lse=lse)
            assert (y == 0).all() and lse.isneginf().all()
    print("PASS extreme scores")


def main():
    extremes()
    for dtype in (BF, FP):
        for paged in (False, True):
            capacity(dtype, paged, 4096, 1)
            capacity(dtype, paged, 6, 4)
    torch.manual_seed(903)
    for t in (BF, FP):
        case("", 3, [3], [0], t)
        case("", 13, [3], [23], t, causal=True, offset=-1, right=8)
        case("", 32, [1], [1025], t, graph=True)
        case("", 8, [2], [19], t, squeeze=True, left=6, right=0, offset=8)
        case("_varlen", 7, [0, 1, 5, 0, 3], [1, 0, 2, 0, 513], t, causal=True, left=28)
        case("_varlen", 4, [1, 2], [0, 0], t, squeeze=True, graph=True)
        case("_paged_varlen", 17, [1, 0, 3], [259, 0, 1], t, page=17, bad=True, causal=True)
        case("_paged_varlen", 16, [1, 5], [11, 3], t, page=8, left=4, right=1, graph=True)
        for p, h in [(1, 1), (1, 64), (8, 4), (17, 8), (64, 128)]:
            case("_paged", h, [1, 1], [257, 0], t, page=p, squeeze=True, bad=h == 8)
        case("_paged", 32, [1, 1], [513, 0], t, page=64, bad=True, causal=True)
        case("_paged", 65, [1], [4113], t, page=1, graph=True)
        case("_paged", 128, [1, 1], [4096, 87], t, page=64, bad=True)
        case("_paged", 37, [1, 1], [259, 24], t, page=8, squeeze=True)
        case("_paged", 5, [3], [513], t, off=17, page=17, left=66, causal=True)
    if NEW:
        for qt in (BF, FP, E4, E5):
            for kt in (E4, E5):
                case("", 16, [1], [257], qt, kt, FP, separate=True)
                case("_varlen", 32, [1, 2], [17, 513], qt, kt, BF, causal=True)
                case("_paged", 8, [1], [1025], qt, kt, E4, page=1, graph=True, squeeze=True)
                case("_paged_varlen", 5, [1, 2], [0, 257], qt, kt, FP, page=17, off=17)
    invalid()
    del mla._handles
    case("", 7, [1], [111], BF)
    torch.cuda.synchronize()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
