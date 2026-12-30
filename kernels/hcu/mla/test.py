# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Absorbed MLA forward with explicit FP32 and FP64 references."""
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
    checked(lambda: mla.dispatch_mla_fp8(q.to(E4), k.to(E5), o, kv_scale=s, q_scale=s.repeat(2)))
    checked(lambda: mla.dispatch_mla_fp8(q, k.to(E4), o.to(E4), kv_scale=s, out_scale=s.repeat(2)))
    checked(lambda: mla.dispatch_mla_fp8(q, k.view(torch.uint8).view(torch.float8_e4m3fnuz), o, kv_scale=s))
    if not NEW:
        for suffix in ("", "_varlen", "_paged", "_paged_varlen", "_paged_csr", "_work_v32"):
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


def same(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def csr_case(dtype, h, steps, page, causal, off=0, cache_type=None):
    compressed = cache_type is not None
    suffix = "_fp8" if compressed else ""
    route = getattr(mla, "dispatch_mla_paged_csr"+suffix)
    old = getattr(mla, "dispatch_mla_paged_varlen"+suffix)
    schedule = getattr(mla, "dispatch_mla_work_v32"+suffix)
    t = steps*2+1
    q, cq = guarded((t, h, 576), dtype, off, True)
    kv, ck = guarded((4, page, 1, 576), cache_type or dtype, off, True)
    y, co = guarded((t, h, 512), FP if compressed else dtype, off)
    z, cz = guarded((t, h), torch.float, off)
    tail = 1 if page <= 64 else 3
    lens = None if page == 1 else ints([page, 0, 0, tail])
    qo = ints([0, steps, steps, steps+1, t])
    ki = ints([0, 1, 1, 1, 4])
    ids = ints([3, 1, 2, 1])
    tab = ints([[3, 0, 0], [0, 0, 0], [0, 0, 0], [1, 2, 1]])
    counts = ints([page, 0, 0, 2*page+tail])
    extra = dict(causal=causal, lse_order="token_major", lse=z, num_kv_splits=1)
    y.fill_(math.nan)
    z.fill_(math.nan)
    route(q, kv, y, qo, ki, ids, lens, steps, **extra)
    golden, log = y.clone(), z.clone()
    zt = torch.empty(h, t, device="cuda")
    old(q, kv, y, qo, tab, counts, steps, 3*page, causal=causal, lse=zt, num_kv_splits=1)
    same(y, golden)
    same(zt.t(), log)
    if compressed:
        scale = torch.ones(1, device="cuda")
        kw = dict(kv_scale=scale, v_scale=scale)
        if dtype in (E4, E5):
            kw["q_scale"] = scale
        route(q, kv, y, qo, ki, ids, lens, steps, 4*page, **kw, **extra)
        same(y, golden)
        same(z, log)
    # One direct tile, one empty tile and two partials. The first slice
    # ends one token before the batch tail, including for P > 1.
    records = ints([[0, -1, 0, steps, 0, 1, 0, 0],
                    [2, -1, steps, steps+1, 1, 1, 0, 0],
                    [3, 0, steps+1, t, 1, 3, tail, 0],
                    [3, steps, steps+1, t, 3, 4, 0, 0]])
    v, cv = guarded((steps*2, h, 512), torch.float, off)
    l, cl = guarded((steps*2, h), torch.float, off)
    for x in (v, l, y, z):
        x.fill_(math.nan)
    # A larger grid with empty workers also exercises the two-panel path.
    jobs = [0, 0, 2, 4] + ([4]*48 if h >= 32 and page != 1 else [])
    schedule(q, kv, y, ids, lens, ints(jobs), records, v, l, causal=causal,
             lse=z.view(t, 1, h, 1), lse_order="token_major", trusted_device_pointers=True)
    mla.reduce_mla_work_splits(v, l, y, ints([0, 0, 2]), ints([[0, steps], [steps+1, t]]),
                               ints([0, steps]), lse=z, lse_order="token_major")
    assert not torch.isnan(v).any() and not torch.isnan(l).any()
    assert not y[steps].count_nonzero() and z[steps].isneginf().all()
    assert not golden[steps].count_nonzero() and log[steps].isneginf().all()
    for start, block in [(0, kv[3]), (steps+1, kv.float()[ints([1, 2, 1]).long()].reshape(-1, 576)[:2*page+tail])]:
        k = block.reshape(-1, 576).double()
        for i in range(steps):
            row = start+i
            visible = k[:max(0, len(k)-steps+1+i)] if causal else k
            a = q[row].double() @ visible.t()/24
            ref = a.softmax(-1) @ visible[:, :512]
            for result, logs in ((golden, log), (y, z)):
                if not len(visible):
                    assert not result[row].count_nonzero() and logs[row].isneginf().all()
                    continue
                error = (ref-result[row].double()).norm()/ref.norm().clamp_min(1e-12)
                assert error < (.009 if dtype == BF else .002), (error, dtype, steps, page)
                torch.testing.assert_close(logs[row].double(), a.logsumexp(-1), rtol=3e-5, atol=3e-5)
    for guard in (cq, ck, co, cz, cv, cl):
        guard()


def csr_edges():
    run = mla.dispatch_mla_paged_csr
    a = torch.randn(1, 32, 576, dtype=BF, device="cuda")
    k = torch.randn(8, 64, 576, dtype=BF, device="cuda")
    y = torch.empty(1, 32, 512, device="cuda", dtype=BF)
    z = torch.empty(1, 32, device="cuda")
    qo = ints([0, 1])
    ids, ki, tail = ints(range(8)), ints([0, 8]), ints([63])
    size = mla.split_workspace_floats(1, 32, 4)
    assert size*4 == mla.split_workspace_bytes(1, 32, 4)
    ws, guard = guarded((size,), torch.float, 17)
    kw = dict(num_kv_splits=4, workspace=ws, lse_order="token_major", lse=z)
    run(a, k, y, qo, ki, ids, tail, 1, **kw)
    out, lse = y.clone(), z.clone()
    run(a, k, y, qo, ki, ids, 1, kv_last_page_lens=tail, **kw)
    same(y, out)
    same(z, lse)
    checked(lambda: run(a, k, y, qo, ki, ids, tail, 1, kv_last_page_lens=tail))
    kw.update(trusted_device_pointers=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run(a, k, y, qo, ki, ids, tail, 1, **kw)
    for bound in (8, 0, 8):
        y.fill_(math.nan)
        ws.fill_(math.nan)
        ki[1] = bound
        graph.replay()
        if bound:
            same(y, out)
            same(z, lse)
            assert torch.isfinite(ws).all()
        else:
            assert not y.count_nonzero() and z.isneginf().all()
    guard()
    for s, e, last, idx in [(-1, 1, 1, 0), (0, 2, 1, 0), (0, 1, -1, 0),
                             (0, 1, 65, 0), (0, 1, 1, -1), (0, 1, 1, 8)]:
        run(a, k, y, qo, ints([s, e]), ints([idx]), ints([last]), 1, **kw)
        assert not y.count_nonzero() and z.isneginf().all()
    run(a, k[:0], y, qo, ints([0, 0]), ints([]), ints([0]), 1, **kw)
    assert not y.count_nonzero() and z.isneginf().all()
    run(a, k, y, qo, ki, ids, tail, 1, 1, **kw)
    same(y[0], k[0, 0, :512].expand(32, -1))
    checked(lambda: run(a, k, y, qo, ki, ids, None, 1))
    checked(lambda: run(a, k, y, qo, ki, ids, tail, 1, workspace=z.flatten(), lse=z.t()))
    checked(lambda: run(a, k, y, qo, ki, ids, tail, 1, num_kv_splits=-1))
    checked(lambda: run(a, k, y, qo, ki, ids, tail, 1, lse_order="invalid"))
    if NEW:
        qa, kb = a.to(E5), k.to(E4)
        fp = y.to(E4)
        mla.dispatch_mla_paged_csr_fp8(qa, kb, fp, qo, ki, ids, tail, 1, **kw)
        raw = fp.clone()
        one = torch.ones(1, device="cuda")
        mla.dispatch_mla_paged_csr_fp8(qa, kb, fp, qo, ki, ids, tail, 1, out_scale=one,
                                       q_scale=one, kv_scale=one, **kw)
        same(raw, fp)
    for dtype in (BF, FP):
        for steps, h in ((1, 128), (2, 64), (4, 32), (8, 16), (1, 64), (2, 32), (4, 16), (1, 16)):
            for page in (1, 24, 64):
                for causal in (True, False):
                    csr_case(dtype, h, steps, page, causal)
        csr_case(dtype, 7, 3, 24, True, 17)
        for heads in (31, 33, 65, 127):
            csr_case(dtype, heads, 3, 24, True)
            csr_case(dtype, heads, 2, 64, False, 17)
    if NEW:
        for qtype in (BF, FP, E4, E5):
            for kt in (E4, E5):
                for i, steps in enumerate((1, 2, 4, 8)):
                    csr_case(qtype, 128//steps, steps, (64, 24, 1, 64)[i], True, 17 if i==1 else 0, kt)
    print("PASS CSR and persistent MLA, FP64, tails, metadata guards and external graph")


def work_edges():
    x = torch.zeros(2, 5, 576, dtype=BF, device="cuda")
    kv = torch.ones(1, 1, 576, dtype=BF, device="cuda")
    y = torch.full((2, 5, 512), 7., device="cuda", dtype=BF)
    z = torch.full((2, 5), 7., device="cuda")
    logs = torch.full((2, 5), -math.inf, device="cuda")
    split = torch.full((2, 5, 512), math.nan, device="cuda")
    kw = dict(lse=z, lse_order="token_major")
    reduce = mla.reduce_mla_work_splits
    # No contribution, followed by an unused slot. Neither may read a NaN partial.
    reduce(split, logs, y, ints([0, 3, 3]), ints([0, 1, 1, 2]), ints([0, -1, 2]), **kw)
    assert not y[0].count_nonzero() and z[0].isneginf().all()
    assert (y[1] == 7).all() and (z[1] == 7).all()
    work = mla.dispatch_mla_work_v32
    ids, ptr = ints([0]), ints([0, 1])
    for start, end in [(-1, 1), (1, 0), (0, 2)]:
        work(x, kv, y, ids, None, ptr, ints([0, -1, 0, 1, start, end, 0, 0]), **kw)
        assert not y[0].count_nonzero() and z[0].isneginf().all()
    item = ints([[0, -1, 0, 1, 0, 1, 0, 0]])
    work(x, kv, y, ids, None, ptr, item, **kw)
    assert (y[0] == 1).all() and not z[0].count_nonzero()
    for bad in [ints([-1, 1]), ints([0, 2])]:
        work(x, kv, y, ids, None, bad, item, **kw)
    assert (y[1] == 7).all() and (z[1] == 7).all()
    checked(lambda: work(x, kv, y, ids, None, ptr, item[:, :7], **kw))
    checked(lambda: work(x, kv, y, ids, None, ptr, item, split, z, **kw))
    if not NEW:
        checked(lambda: mla.dispatch_mla_work_v32_fp8(x, kv, y, ids, None, ptr, item))
        checked(lambda: mla.dispatch_mla_paged_csr_fp8(x, kv, y, ptr, ptr, ids, None, 1))
    if torch.cuda.device_count() >= 2:
        dev, stream = torch.cuda.current_device(), torch.cuda.current_stream()
        other = 1 if dev == 0 else 0
        with torch.cuda.device(other):
            foreign = ints([0])
            checked(lambda: work(x, kv, y, foreign, None, ptr, item, trusted_device_pointers=True))
            mla.dispatch_mla_paged_csr(x, kv, y, ptr, ptr, ids, None, 1, **kw)
            assert torch.cuda.current_device() == other
        assert torch.cuda.current_stream() == stream and (y[0] == 1).all()
        print("PASS MLA device and stream restoration")
    print("PASS work and reduce guards")


def folded():
    work, reduce = mla.dispatch_mla_work_v32, mla.reduce_mla_work_splits
    ids, wi = ints([0, 1]), ints([0, 2])
    for m, h in ((2, 64), (4, 32), (8, 16), (3, 37)):
        info = ints([[0, 0, 0, m, 0, 1, 1, 0], [0, m, 0, m, 1, 2, 0, 0]])
        q = torch.zeros(m, h, 576, dtype=BF, device="cuda")
        k = torch.full((2, 1, 576), 2., dtype=BF, device="cuda")
        k[1].fill_(6)
        y = torch.full((m, h, 512), -7., dtype=BF, device="cuda")
        z = torch.full((m, h), -3., device="cuda")
        v, cv = guarded((2, m, h, 512), torch.float, 17)
        l, cl = guarded((2, m, h), torch.float, 17)
        kw = dict(lse=z, lse_order="token_major")
        work(q, k, y, ids, None, ints([0]), ints([]).view(0, 8), v, l, **kw)
        assert (y == -7).all() and (z == -3).all() and (l == 3).all() and (v == 3).all()
        checked(lambda: work(q, k, y, ids, None, ints([0]), info, v, l[:, :, :-1].contiguous()))
        checked(lambda: work(q, k, y, ids, None, wi, info, v.view(2, h, m, 512), l))
        checked(lambda: work(q, k, y, ids, None, wi, info, v, l.view(2, h, m)))
        for x in (v, v.view(2, m*h, 512)):
            for a in (l, l[..., None], l.view(2, m*h), l.view(2, m*h, 1)):
                v.fill_(math.nan)
                l.fill_(math.nan)
                work(q, k, y, ids, None, wi, info, x, a, **kw)
                assert (v[0] == 2).all() and (v[1] == 6).all() and (l == 0).all()
                l[0].fill_(math.inf)
                for second, expected in ((0., 2), (math.inf, 4), (-math.inf, 2)):
                    l[1].fill_(second)
                    reduce(x, a, y, wi, ints([[0, m]]), ints([0, m]), **kw)
                    assert (y == expected).all() and z.isposinf().all()
        cv()
        cl()
    # Drive both split joins with positive overflow from finite inputs.
    for h, off in ((1, 0), (16, 0), (64, 0), (35, 17)):
        q, cq = guarded((1, h, 576), BF, off)
        k, ck = guarded((2, 16, 576), BF, off)
        q.zero_()
        q[..., 512] = 64.
        k[0].fill_(2.)
        k[1].fill_(6.)
        k[..., 512] = 64.
        y, cy = guarded((1, h, 512), BF, off)
        z = torch.empty(1, h, device="cuda")
        ws = torch.empty(mla.split_workspace_floats(1, h, 2), device="cuda")
        kw = dict(num_kv_splits=2, workspace=ws, softmax_scale=1.e37, lse_order="token_major")
        for dense in (False, True):
            y.fill_(math.nan)
            z.fill_(math.nan)
            if dense:
                mla.dispatch_mla(q[:, None], k.view(1, 32, 576), y[:, None], lse=z[:, None], **kw)
            else:
                mla.dispatch_mla_paged_csr(q, k, y, ints([0, 1]), wi, ids, 1,
                                          kv_last_page_lens=ints([16]), lse=z, **kw)
            assert (y == 4).all() and z.isposinf().all() and ws[:2*h].isposinf().all()
        cq()
        ck()
        cy()
    print("PASS folded MTP, zero workers, infinite LSE and mixed keywords")


def dequant_v40(x, rope):
    # Reference observes only the specified payload and 14 exponent bytes.
    raw = x.view(torch.uint8)
    scales = (raw[..., 448:462].int() << 23).view(torch.float32).double()
    data = x[..., :448].float().double().unflatten(-1, (14, 32))
    return torch.cat(((data * scales[..., None]).flatten(-2), rope.double()), dim=-1)


def v40_case(h, s, page, *, off=0, wide=False, paired=True, left=-1, bad=False):
    guards = []

    def alloc(shape, dtype):
        x, check = guarded(shape, dtype, off)
        guards.append(check)
        return x

    def make(shape):
        x = alloc((*shape, 512), E4)
        x.copy_((torch.randn(x.shape, device="cuda") * .25).to(E4))
        b = x.view(torch.uint8)
        b[..., 462:] = 0
        if wide:
            e = ints([0, 115, 116, 120, 125, 126, 127, 128, 129, 130, 132, 135, 139, 140])
        else:
            e = torch.randint(126, 129, (*shape, 14), device="cuda", dtype=torch.uint8)
        if paired:
            e = e[..., ::2].repeat_interleave(2, -1)
        b[..., 448:462] = e
        r = alloc((*shape, 64), BF)
        r.normal_()
        return x, r

    # Empty query segment, an ordinary sequence and a sequence with no KV.
    t = s + 1
    q, qr = make((t, h))
    pages = 5 if page > 1 else 67
    k, kr = make((pages, page))
    y, l = alloc((t + 3, h, 512), BF), alloc((t + 3, h), torch.float32)
    tail = max(1, page - 5)
    nk = (pages - 1) * page + tail
    ids = ints([(3 * i + 1) % pages for i in range(pages)])
    ids[1] = ids[0]
    if bad:
        ids[0], ids[2] = -1, pages + 1
    lens = None if page == 1 else ints([0, tail, 0])
    qi, ki = ints([0, 0, s, t]), ints([0, 0, pages, pages])
    qn, rp = alloc((t + 3, h, 512), E4), alloc((t + 3, h, 64), BF)
    qn[:t].copy_(q)
    rp[:t].copy_(qr)
    args = (qn, rp, k.unsqueeze(2), kr, y)
    scale = 2. ** -30 if wide else 1. / math.sqrt(512.)
    sink = torch.linspace(-3., 3., h, device="cuda")
    sink[0], sink[-1] = -math.inf, 100.
    ws = alloc((mla.split_workspace_floats(t + 3, h, 4),), torch.float32)
    opt = dict(lse_order="token_major", lse=l, softmax_scale=scale, causal=True)
    run = mla.dispatch_mla_paged_csr_v40

    def reset():
        y.fill_(math.nan)
        l.fill_(math.nan)

    def result():
        assert y[t:].isnan().all() and l[t:].isnan().all()
        assert not y[t-1].count_nonzero()
        return y[:t].clone(), l[:t].clone()

    def equal(v, ref):
        for a, b in zip(v, ref):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    def csr(sc, count, trust=False):
        reset()
        run(*args, qi, ki, ids, s, kv_last_page_lens=lens, attn_sink=sc, **opt,
            window_left=left, num_kv_splits=count, workspace=ws, trusted_device_pointers=trust)
        return result()

    def check(v, sc):
        valid = (ids >= 0) & (ids < pages)
        cache = dequant_v40(k, kr)[ids.clamp(0, pages-1).long()].flatten(0, 1)[:nk]
        raw = dequant_v40(qn[:s], rp[:s]) @ cache.T * scale
        stop = torch.arange(nk-s, nk, device="cuda")[:, None]
        pos = torch.arange(nk, device="cuda")
        mask = (pos <= stop) & valid.repeat_interleave(page)[:nk]
        if left >= 0:
            mask &= pos >= stop - left
        raw.masked_fill_(~mask[:, None, :], -math.inf)
        if sc is not None:
            raw = torch.cat((raw, sc[None, :, None].expand(s, h, 1)), -1)
        gold = torch.nan_to_num(raw.softmax(-1))[..., :nk] @ cache
        expected = raw.logsumexp(-1)
        rel = (v[0][:s].double()-gold).norm() / gold.norm().clamp_min(1.e-10)
        assert rel < .009, (h, s, page, off, rel)
        torch.testing.assert_close(v[1][:s].double(), expected, rtol=2.e-5, atol=2.e-5)
        zero = torch.full_like(sink, -math.inf) if sc is None else sc
        assert torch.equal(v[1][s], zero)

    plain = csr(None, 1)
    equal(csr(torch.full_like(sink, -math.inf), 1), plain)
    check(plain, None)
    one = csr(sink, 1)
    many = csr(sink, 4)
    check(one, sink)
    check(many, sink)
    for pad in (255, 127, None):
        for data in (qn, k):
            padding = data.view(torch.uint8)[..., 462:]
            if pad is None:
                padding.random_(0, 256)
            else:
                padding.fill_(pad)
        equal(csr(sink, 4, True), many)
    if left < 0:
        ptr = ints([0, 0, 3])
        # Two partial records plus one direct empty record in a single worker.
        rem = nk - 2 * page
        info = ints([[1, 0, 0, s, 0, 2, rem, 0], [1, s, 0, s, 2, pages, 0, 0],
                     [2, -1, s, t, pages, pages, 0, 0]])
        split = alloc((2, s, h, 512), torch.float32)
        logs = alloc((2, s*h, 1), torch.float32)
        reset()
        mla.dispatch_mla_work_v40(*args, ids, lens, ptr, info, split, logs, sink, **opt)
        mla.reduce_mla_work_splits(split, logs, y, ints([0, 2]), ints([0, s]), ints([0, s]),
                                   lse=l, lse_order="token_major")
        check(result(), sink)
        info = ints([[1, -1, 0, s, 0, pages, 0, 0], [2, -1, s, t, pages, pages, 0, 0]])
        reset()
        mla.dispatch_mla_work_v40(*args, ids, lens, ints([0, 2]), info, attn_sink=sink, **opt)
        check(result(), sink)
    for guard in guards:
        guard()
    print("PASS v4.0 reference", h, s, page, off, wide, paired, left, bad)


def v40_contract():
    run = mla.dispatch_mla_paged_csr_v40
    work = mla.dispatch_mla_work_v40
    for h, s in ((5, 2), (16, 1), (128, 1), (64, 2)):
        n = 64
        q = torch.zeros(s, h, 512, device="cuda").to(E4)
        k = torch.ones(n, 1, 512, device="cuda").to(E4)
        k.view(torch.uint8)[..., 448:462] = 127
        r = torch.zeros(s, h, 64, device="cuda", dtype=BF)
        v = torch.ones(n, 1, 64, device="cuda", dtype=BF)
        o = torch.empty(s, h, 512, device="cuda", dtype=BF)
        l = torch.empty(s, h, device="cuda")
        a, b, ids = ints([0, s]), ints([0, n]), ints(range(n))
        sink = torch.zeros(h, device="cuda")
        buf = torch.empty(mla.split_workspace_floats(s, h, 4), device="cuda")
        opts = dict(lse=l, lse_order="token_major")
        args = (q, r, k, v, o, a, b, ids)

        def call(*tail, splits=1, **kw):
            o.fill_(math.nan)
            l.fill_(math.nan)
            run(*args, *tail, num_kv_splits=splits, workspace=buf, **opts, **kw)
            return o.clone(), l.clone()

        ref = call(None, s, n, sink)
        assert (ref[0] == n/(n+1)).all()
        for actual in (call(None, s, None, sink), call(None, s, sink),
                       call(s, None, sink, kv_last_page_lens=None),
                       call(s, n, sink, kv_last_page_lens=None),
                       call(s, sink, kv_last_page_lens=None),
                       call(s, kv_last_page_lens=None, max_seqlen_k=None, attn_sink=sink)):
            assert all(torch.equal(x, y) for x, y in zip(actual, ref))
        plain = call(None, s, None)
        assert (plain[0] == 1).all()
        assert all(torch.equal(x, y) for x, y in zip(plain, call(s, kv_last_page_lens=None)))
        checked(lambda: call(None, s, None, sink, max_seqlen_k=n))
        checked(lambda: call(None, s, 2**34, sink))

        sink[0], sink[2], sink[3] = -math.inf, math.inf, math.nan
        ptr = ints([0, 2] + [2]*40)
        info = ints([[0, 0, 0, s, 0, 32, 32, 0], [0, s, 0, s, 32, n, 0, 0]])
        split = torch.empty(2, s*h, 512, device="cuda")
        logs = torch.empty(2, s, h, device="cuda")

        def check():
            assert (o[:, 0] == 1).all() and (o[:, 1] == n/(n+1)).all()
            assert (l[:, 0]-math.log(n)).abs().max() < 1.e-6
            assert (l[:, 1]-math.log1p(n)).abs().max() < 1.e-6
            assert not o[:, 2].count_nonzero() and l[:, 2].isposinf().all()
            assert o[:, 3].isnan().all() and l[:, 3].isnan().all()

        for count in (1, 4):
            call(s, None, sink, splits=count)
            check()
        o.zero_()
        l.zero_()
        work(q, r, k, v, o, ids, None, ptr, info, split, logs, sink, **opts)
        assert logs[0].isfinite().all() and logs[1, :, 3].isnan().all()
        # The poisoned partial may occur before a finite partial.
        for mapping in ([0, s], [s, 0]):
            mla.reduce_mla_work_splits(split, logs, o, ints([0, 2]), a, ints(mapping), **opts)
            check()
        # Finite BF16 inputs with a positive overflowing dot and an infinite sink.
        r.fill_(2.**100)
        v.fill_(2.**36)
        call(s, None, sink)
        assert (o[:, 2, :448] == n/(n+1)).all() and l[:, 2].isposinf().all()
        assert o[:, 2].isfinite().all()
    print("PASS v4.0 optional bounds, NaN propagation and infinite sinks")


def v40():
    run = mla.dispatch_mla_paged_csr_v40
    work = mla.dispatch_mla_work_v40
    if not NEW:
        for f in (run, work):
            try:
                f(None, None, None, None, None)
            except ValueError as ex:
                assert "requires gfx938" in str(ex)
            else:
                raise AssertionError("unexpected v4.0 support")
        print("PASS reject v4.0")
        return
    v40_contract()
    for h, s in ((128, 1), (64, 2), (32, 4), (16, 8), (64, 1), (32, 2), (16, 4), (16, 1)):
        for p in (1, 24, 64):
            v40_case(h, s, p, paired=p == 1)
    v40_case(17, 3, 64, off=17, bad=True)
    v40_case(5, 2, 1, wide=True, paired=False)
    v40_case(32, 4, 64, wide=True, paired=False)
    v40_case(17, 3, 64, bad=True, left=11)

    # All real scores are zero. With a zero sink, each of the n+1 keys
    # has the same probability. Distinct V slices expose partial PV bugs.
    h, s = 64, 4
    q = torch.zeros(s, h, 512, device="cuda").to(E4)
    k = torch.ones(2, 64, 512, device="cuda").to(E4)
    k.view(torch.uint8)[..., 448:462] = 127
    qr = torch.zeros(s, h, 64, device="cuda", dtype=BF)
    kr = torch.full((2, 64, 64), 2., device="cuda", dtype=BF)
    y = torch.empty(s, h, 512, device="cuda", dtype=BF)
    lse = torch.empty(h, s, device="cuda")
    sink = torch.zeros(h, device="cuda")
    tail, ki, ids = ints([64]), ints([0, 2]), ints([1, 0])
    ws = torch.empty(mla.split_workspace_floats(s, h, 4), device="cuda")
    qi = ints([0, s])
    args = (q, qr, k, kr, y, qi, ki, ids, tail, s)

    def call(splits):
        run(*args, lse=lse, workspace=ws, num_kv_splits=splits, causal=True,
            attn_sink=sink, trusted_device_pointers=True)

    call(4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call(4)
    for count, last in ((2, 64), (1, 1), (0, 0), (2, 3), (2, 64)):
        ki[1], tail[0] = count, last
        n = max(0, (count - 1) * 64 + last)
        call(1)
        one, z = y.clone(), lse.clone()
        call(4)
        many, zz = y.clone(), lse.clone()
        y.fill_(math.nan)
        lse.fill_(math.nan)
        graph.replay()
        assert torch.equal(y, many) and torch.equal(lse, zz)
        assert torch.equal(one, many)
        torch.testing.assert_close(z, zz, rtol=1.e-6, atol=1.e-6)
        for i in range(s):
            u = max(0, n - s + i + 1)
            ref = u / (u + 1)
            assert (y[i, :, :448] == ref).all() and (y[i, :, 448:] == 2*ref).all()
            assert (lse[:, i]-math.log1p(u)).abs().max() < 1.e-6
    run(q, qr, k[:0], kr[:0], y, qi, ints([0, 0]), ids[:0], ints([0]), s, lse=lse)
    assert not y.count_nonzero() and lse.isneginf().all()
    checked(lambda: run(*args, attn_sink=sink[:-1]))
    checked(lambda: run(*args, lse=lse, workspace=lse.flatten()))
    checked(lambda: run(q.view(E5), *args[1:]))
    checked(lambda: run(q, qr, k, kr, q.view(BF), *args[5:]))
    if torch.cuda.device_count() > 1:
        with torch.cuda.device(1):
            call(1)
            assert torch.cuda.current_device() == 1
            checked(lambda: run(*args, attn_sink=sink.to("cuda:1")))
            assert torch.cuda.current_device() == 1
    print("PASS v4.0 sink once, split graph replay, empty, masked and device checks")


def main():
    v40()
    extremes()
    for dtype in (BF, FP):
        for paged in (False, True):
            capacity(dtype, paged, 4096, 1)
            capacity(dtype, paged, 6, 4)
    torch.manual_seed(903)
    csr_edges()
    work_edges()
    folded()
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
