# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Production API checks, including imported-function lifetime and both RoPE layouts."""
import subprocess
import sys

import torch
import torch.nn.functional as F
import tk_epilogue
import tk_kernel

run = tk_epilogue.dispatch


def imports():
    for order in ("import tk_epilogue; assert 'torch' not in sys.modules; import torch",
                  "import torch; import tk_epilogue"):
        subprocess.run([sys.executable, "-c", f"""import sys
{order}
f = tk_epilogue.dispatch
del tk_epilogue._handles
x = torch.ones((8,8), device='cuda', dtype=torch.float16)
y = torch.empty_like(x)
f('scale', x, x, y, scale=0.5)
assert y.eq(4).all()
"""], check=True)


def check(dtype, m, n, k, pad):
    def data(*dims, fp=False):
        return torch.randn(*dims, device="cuda", dtype=torch.float32 if fp else dtype)

    def verify(name, ref, **kw):
        buf = torch.full((ref.numel()+2*pad,), -123, device="cuda", dtype=dtype)
        y = buf[pad:pad+ref.numel()].view_as(ref).fill_(torch.nan)
        run(name, x, w, y, **kw)
        assert buf[:pad].eq(-123).all() and buf[pad+ref.numel():].eq(-123).all()
        error = (y.double()-ref).norm() / ref.norm().clamp_min(1e-20)
        assert error < (0.006 if dtype == torch.bfloat16 else 0.001), (name, error)
        return y

    x, w = data(m, k), data(n, k)
    a = x.double() @ w.double().T
    gamma, add, r = data(n), data(m, n), data(m, fp=True)
    out = verify("noop", a)
    other = torch.empty_like(out)
    tk_kernel.dispatch_micro(x, w, other)
    assert torch.equal(out.view(torch.int16), other.view(torch.int16))
    verify("silu", F.silu(a))
    verify("bias", a+gamma, bias=gamma)
    verify("scale", a*0.25, scale=0.25)
    verify("scale", a*r[0], scale=r[:1])
    verify("residual_add", a+add, residual=add)
    z = a*r[:, None]
    verify("rmsnorm", z, r=r)
    verify("rmsnorm_scale", z*gamma, r=r, gamma=gamma)
    for name, val, kw in [("swiglu", a, {}), ("rmsnorm_swiglu", z, dict(r=r))]:
        gate, up = val.chunk(2, 1)
        verify(name, F.silu(gate)*up, **kw)
    c, s = data(m, 1), data(m, 1)
    for inter in (True, False):
        def rotate(val):
            l, h = val[:, ::2], val[:, 1::2]
            b = s if not inter else -s
            return torch.stack((l*c-h*b, h*c+l*b), -1).flatten(1)
        kw = dict(cos_sin=torch.cat((c, s), 1)) if inter else dict(cos=c, sin=s)
        verify("rope", rotate(a), **kw)
        verify("rmsnorm_rope", rotate(z), r=r, **kw)
        ok, ov = data(m, 18), data(m, 18)
        wk, wv = data(18, k), data(18, k)
        verify("qkv", rotate(z), r=r, wk=wk, wv=wv, out_k=ok, out_v=ov, **kw)
        for y, ref in [(ok, rotate((x.double() @ wk.double().T)*r[:, None])),
                       (ov, (x.double() @ wv.double().T)*r[:, None])]:
            assert (y.double()-ref).norm()/ref.norm() < (0.006 if dtype == torch.bfloat16 else 0.001)
    for name in ("inv_rms", "residual_rms", "residual_rms_gamma"):
        kw = dict(r=r, eps=1e-6)
        h = a
        if name != "inv_rms":
            h = a+add
            kw.update(residual=add)
        if name == "residual_rms_gamma":
            kw.update(hg=data(m, n), gamma=gamma, partials=data((n+15)//16, m, fp=True))
        verify(name, h, **kw)
        if "hg" in kw:
            assert (kw["hg"].double()-h*gamma).norm()/(h*gamma).norm() < (
                0.006 if dtype == torch.bfloat16 else 0.001)
        ref = (h.square().mean(1)+1e-6).rsqrt()
        assert (r.double()-ref).norm()/ref.norm() < 3e-6


def reject(dtype):
    x = torch.ones(16, 16, dtype=dtype, device="cuda")
    y = torch.full_like(x, -123)
    r = torch.ones(16, dtype=torch.float32, device="cuda")
    gamma = x[0]
    bad = [("silu", x, {}), ("silu", y.T, {}), ("noop", y, dict(r=r)),
           ("bias", y, dict(bias=x)), ("bias", y, dict(bias=y[0])),
           ("residual_add", y, dict(residual=y)), ("scale", y, dict(scale=True)),
           ("scale", y, dict(scale=float("inf"))), ("scale", y, dict(scale=r)),
           ("rmsnorm", y, dict(r=gamma)), ("rmsnorm_scale", y, dict(r=r)),
           ("swiglu", y, {}), ("rope", y, dict(cos=x, sin=x)),
           ("rope", y, dict(cos_sin=x, cos=x)), ("residual_rms", y, dict(r=r)),
           ("inv_rms", y, dict(r=r, partials=r.view(1, -1))),
           ("inv_rms", y, dict(r=r, partials=y)), ("bias", y, dict(bias=gamma._neg_view())),
           ("qkv", y, dict(r=r, cos_sin=x, wk=x, wv=x, out_k=x.clone(), out_v=y)),
           ("residual_rms_gamma", y, dict(r=r, residual=x, gamma=gamma, hg=y))]
    bad += [("inv_rms", y, dict(r=r, eps=v)) for v in (False, 0, -1, float("nan"), float("inf"))]
    if torch.cuda.device_count() > 1:
        bad.append(("bias", y, dict(bias=gamma.to("cuda:1"))))
    for name, dst, kw in bad:
        try:
            run(name, x, x, dst, **kw)
        except (ValueError, TypeError):
            continue
        raise AssertionError((name, kw))
    assert y.eq(-123).all() and r.eq(1).all() and x.eq(1).all()
    return len(bad)


if __name__ == "__main__":
    imports()
    torch.manual_seed(719)
    with torch.cuda.stream(torch.cuda.Stream()):
        for t in (torch.bfloat16, torch.float16):
            for shape in [(17, 130, 33, 9), (1, 128, 4096, 0), (128, 256, 128, 0)]:
                check(t, *shape)
            print("PASS epilogue", t, "rejections", reject(t))
