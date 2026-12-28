# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.


"""Exact integer, dyadic scale, quantization, stream and graph checks."""
import torch
import tk_int8 as op

mm = op.dispatch_scaled_mm
quant = op.dynamic_quant
fp8 = torch.float8_e4m3fn
extended = torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938")
floats = (torch.float32, torch.bfloat16, torch.float16)


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("accepted an invalid argument")


def guarded(m, n, dtype, pad=17):
    storage = torch.full((m*n + 2*pad,), 53, device="cuda",
                         dtype=torch.uint8 if dtype == fp8 else dtype)
    view = storage.view(dtype)[pad:pad+m*n].view(m, n)

    def check():
        if pad:
            assert (storage[:pad] == 53).all() and (storage[-pad:] == 53).all()
    return view, check


def gemm(m, n, k, pad=17):
    a, ga = guarded(m, k, torch.int8, pad)
    b, gb = guarded(n, k, torch.int8, pad)
    a.random_(-16, 17)
    b.random_(-16, 17)
    # The absolute sum is bounded by 256*K in these cases.
    dot = a.float() @ b.float().T
    z, gz = guarded(m, n, torch.int32, pad)
    mm(a, b, z)
    assert torch.equal(z, dot.int())
    gz()
    kg = (k+127)//128

    def scales(i, j):
        x, _ = guarded(i, j, torch.float32, pad)
        return x.random_(1, 5).div_(64)

    for mode in "TRBFG":
        kw = {}
        if mode in "TR":
            sa = scales(m if mode == "R" else 1, 1)
            sb = scales(1, n if mode == "R" else 1)
            ref = dot * sa * sb
            sa, sb = sa.flatten(), sb.flatten()
            if mode == "T":
                sa = sa.squeeze()
        else:
            sa = scales(kg, m).T if mode == "F" else scales(m, kg)
            sb = scales(n if mode == "G" else (n+127)//128, kg)
            s = sb if mode == "G" else sb.repeat_interleave(128, 0)[:n]
            ref = torch.zeros_like(dot)
            for g in range(kg):
                j = slice(128*g, 128*(g+1))
                local = a[:, j].float() @ b[:, j].float().T
                ref.addcmul_(local, sa[:, g:g+1] * s[:, g])
            kw = {"group_k": 128}
        for dtype in floats:
            out, check = guarded(m, n, dtype, pad)
            mm(a, b, out, sa, sb, **kw)
            assert torch.equal(out, ref.to(dtype)), (mode, dtype, m, n, k)
            check()
    ga()
    gb()
    print("PASS GEMM", m, n, k, pad)


def wrap():
    one = torch.ones((), device="cuda")
    for n, k in [(1, 131071), (64, 131072), (1, 131073), (64, 8192)]:
        a = torch.full((n, k), -128, device="cuda", dtype=torch.int8)
        b = a.clone()
        if k == 8192:
            # Place a single low bit between cancelling large partials.
            b[:, k//2:] = 127
            a[:, k//2-1] = b[:, k//2-1] = 1
        ref = int((a[0].long() * b[0]).sum())
        ref = (ref + 2**31) % 2**32 - 2**31
        z = torch.empty(n, n, dtype=torch.int32, device="cuda")
        mm(a, b, z, None, None)
        assert (z == ref).all()
        y = z.float()
        for length in (1, n):
            sa = one.expand(length).contiguous()
            mm(a, b, y, sa, sa)
            assert torch.equal(y, z.float())
    print("PASS wrap, cancellation and integer Split-K")


def activations(dtype, target, k, mode, pad=17):
    m = 7
    x, gx = guarded(m, k, dtype, pad)
    x.normal_()
    x[0].zero_()
    x[1].fill_(1e-20)
    x[2, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    x[3, 0] = torch.finfo(dtype).max
    x[4, :5] = torch.tensor([127., 0.5, 1.5, -2.5, -3.5])
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    x[5, :5] = torch.tensor([tiny, -tiny, -126.5, 126.5, 127.])
    g = k if mode == "T" else 128
    kg = (k+g-1)//g
    y, gy = guarded(m, k, target, pad)
    s, gs = guarded(kg, m, torch.float32) if mode == "F" else guarded(m, kg, torch.float32)
    if mode == "F":
        s = s.T
    quant(x, y, s, group_k=None if mode == "T" else 128)
    v = torch.nan_to_num(x.cpu().float(), nan=0., posinf=0., neginf=0.)
    v = torch.nn.functional.pad(v, (0, kg*g-k)).reshape(m, kg, g)
    limit = 127 if target == torch.int8 else 448
    scale = v.abs().amax(-1).clamp_min(1e-10) / limit
    expected = (v / scale.unsqueeze(-1)).reshape(m, -1)[:, :k].clamp(-limit, limit)
    if target == torch.int8:
        expected = expected.round()
    ref = expected.to(target).view(torch.uint8)
    torch.testing.assert_close(s.cpu(), scale, rtol=1.2e-7, atol=0)
    assert torch.equal(y.view(torch.uint8).cpu(), ref), (mode, dtype, target, k)
    gx()
    gy()
    gs()


def negative():
    a = torch.zeros(32, 128, device="cuda", dtype=torch.int8)
    z = a[0].view(torch.int32).expand(32, -1).contiguous()
    s = torch.ones(32, 1, device="cuda")
    y = z.float()
    reject(mm, a, a, z, s, s.T)
    reject(mm, a, a, z, group_k=128)
    reject(mm, a, a, y)
    reject(mm, a, a, y, s, None)
    reject(mm, a, a, y, s, s.T, group_k=True)
    reject(mm, a, a, a.view(torch.int32))
    reject(mm, a.cpu(), a, z)
    reject(mm, a[:0], a, z)
    reject(mm, a[:, ::2], a, z)
    reject(mm, a, a, y, s.half(), s.T)
    reject(mm, a, a, y, s, s)
    reject(mm, a, a, y, y[0], s.T)
    reject(quant, a.half(), a, s.flatten())
    reject(quant, a.float(), a, s)
    reject(quant, a.half(), a, a.view(torch.float32)[0].view(32, 1))
    reject(quant, a.half(), a, s, group_k=64)
    if not extended:
        reject(quant, a.half(), torch.empty_like(a, dtype=fp8), s)
    print("PASS invalid argument rejection")


def graph():
    x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    a = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty(32, 64, device="cuda").T
    b = torch.randint(-8, 9, a.shape, device="cuda", dtype=torch.int8)
    sb = torch.ones(1, 32, device="cuda")
    z = torch.empty(64, 64, device="cuda")
    raw = z.int()

    def run():
        quant(x, a, s, group_k=128)
        mm(a, b, z, s, sb, group_k=128)
        mm(a, b, raw)

    run()
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
        run()
    for _ in range(2):
        x.normal_()
        capture.replay()
        local = [a[:, j:j+128].float() @ b[:, j:j+128].float().T for j in range(0, 4096, 128)]
        assert torch.equal(raw, sum(local).int())
        ref = torch.zeros_like(z)
        for g, dot in enumerate(local):
            ref.addcmul_(dot, s[:, g:g+1])
        torch.testing.assert_close(z, ref, atol=2e-3, rtol=1e-5)
    print("PASS dynamic quantization to B128 F and raw graph replay")


if __name__ == "__main__":
    # Both bound functions retain the capsule even before lazy initialization.
    del op._handles
    torch.manual_seed(876)
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in [(1, 1, 1), (65, 131, 257), (64, 128, 64), (64, 64, 4096),
                      (1024, 1024, 128, 0), (1024, 1024, 64, 0), (2048, 2048, 64, 0), (1024, 1024, 64, 17)]:
            gemm(*shape)
        wrap()
        negative()
        for dt in floats[1:]:
            for dst in ([torch.int8, fp8] if extended else [torch.int8]):
                for width in (5, 127, 128, 129, 4097):
                    for how in "TCF":
                        activations(dt, dst, width, how)
                for width in (128, 256, 512, 768, 1024, 1536, 2048, 4096, 4104, 8192):
                    for how in "TCF":
                        activations(dt, dst, width, how, 0)
                print("PASS quant", dt, dst)
        graph()
    torch.cuda.synchronize()
