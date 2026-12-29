# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""One pre-norm causal GQA decoder with explicit residual gradient merges."""

import torch
import tk_ops
import tk_ops_bwd
import tk_train as C
from training import _add, _mm, _new, linear, fp8_linear, swiglu, geglu, cross_entropy


class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n):
        return tuple(x.view_as(x) for _ in range(n))

    @staticmethod
    def backward(ctx, *grads):
        total = grads[0]
        for g in grads[1:]:
            total = _add(total, g)
        return total, None


class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual):
        return _add(x, residual)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


class RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        y = _new(x)
        tk_ops.dispatch_rmsnorm(x, w, y)
        ctx.save_for_backward(x, w)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dx, dw = _new(x), _new(w)
        tk_ops_bwd.rmsnorm_backward(grad, x, w, dx, dw=dw)
        return dx, dw


class Rotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        y = _new(x)
        tk_ops.dispatch_rotary(x.view(1, 1, -1, 64), cos, sin, y.view(1, 1, -1, 64))
        return y

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        dx = _new(grad)
        tk_ops_bwd.rotary_backward(grad.view(1, 1, -1, 64), cos, sin, dx.view(1, 1, -1, 64))
        return dx, None, None


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        y = _new(q)
        lse = _new(q, (q.shape[0], q.shape[2], q.shape[1]), torch.float32)
        tk_ops.dispatch_attention(q, k, v, y, causal=True, lse=lse)
        ctx.save_for_backward(q, k, v, y, lse)
        return y

    @staticmethod
    def backward(ctx, grad):
        q, k, v, y, lse = ctx.saved_tensors
        dq, dk, dv = _new(q), _new(k), _new(v)
        tk_ops_bwd.attention_backward(grad, q, k, v, y, lse, dq, dk, dv, causal=True)
        return dq, dk, dv


def composed_decoder(params, tables, ids, act="silu", fp8=False):
    x, norm, wq, wk, wv, wo, ff_norm, pair, down, final_norm, head = params
    def projection(a, w):
        if not fp8:
            return linear(a, w)
        return fp8_linear(a, w, "B128" if fp8 == "B128" else "T")

    inp, skip = Fork.apply(x, 2)
    a, b, c = Fork.apply(RMS.apply(inp, norm), 3)
    q = Rotation.apply(projection(a, wq), *tables[:2])
    k = Rotation.apply(projection(b, wk), *tables[2:])
    v = projection(c, wv)
    seq = x.shape[0]
    y = Attention.apply(*(u.view(1, seq, -1, 64) for u in (q, k, v)))
    hidden = Residual.apply(projection(y.view_as(x), wo), skip)
    inp, skip = Fork.apply(hidden, 2)
    packed = projection(RMS.apply(inp, ff_norm), pair)
    gated = swiglu(packed) if act == "silu" else geglu(packed, None, act)
    out = Residual.apply(projection(gated, down), skip)
    logits = projection(RMS.apply(out, final_norm), head)
    return cross_entropy(logits, ids)


# The half precision block uses one autograd node for the decoder body.
# Keep the public loss node separate so reduction and gradient broadcast
# retain exactly the same semantics as in the compositional version.
class _Body(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm, wq, wk, wv, wo, ff_norm, pair, down, end, head,
                cq, sq, ck, sk, act):
        def rms(a, w):
            y = _new(a)
            tk_ops.dispatch_rmsnorm(a, w, y)
            return y

        def project(a, w, c=None, s=None):
            x = _mm(a, w, "NT").view(1, a.shape[0], -1, 64)
            if c is None:
                return x
            y = _new(x)
            tk_ops.dispatch_rotary(x.view(1, 1, -1, 64), c, s, y.view(1, 1, -1, 64))
            return y

        f = rms(x, norm)
        q, k, v = project(f, wq, cq, sq), project(f, wk, ck, sk), project(f, wv)
        a = _new(q)
        lse = _new(q, (1, q.shape[2], x.shape[0]), torch.float32)
        tk_ops.dispatch_attention(q, k, v, a, causal=True, lse=lse)
        hidden = _add(_mm(a.view_as(x), wo, "NT"), x)
        h = rms(hidden, ff_norm)
        gu = _mm(h, pair, "NT")
        u = _new(gu, (x.shape[0], gu.shape[1]//2))
        C.glu(gu, None, u, act)
        residual = _add(_mm(u, down, "NT"), hidden)
        z = rms(residual, end)
        ctx.act = act
        ctx.save_for_backward(x, norm, wq, wk, wv, wo, ff_norm, pair, down, end, head,
                              cq, sq, ck, sk, f, q, k, v, a, lse, hidden, h, gu, u, residual, z)
        return _mm(z, head, "NT")

    @staticmethod
    def backward(ctx, grad):
        (x, norm, wq, wk, wv, wo, ff_norm, pair, down, end, head,
         cq, sq, ck, sk, f, q, k, v, a, lse, hidden, h, gu, u, residual, z) = ctx.saved_tensors

        def linear_grad(g, a, w):
            return _mm(g, w, "NN"), _mm(g, a, "TN")

        def rms_grad(g, a, w):
            dx, dw = _new(a), _new(w)
            tk_ops_bwd.rmsnorm_backward(g, a, w, dx, dw=dw)
            return dx, dw

        def unrotate(g, c, s):
            dx = _new(g, (x.shape[0], g.shape[2]*64))
            tk_ops_bwd.rotary_backward(g.view(1, 1, -1, 64), c, s, dx.view(1, 1, -1, 64))
            return dx

        dz, dhead = linear_grad(grad, z, head)
        skip, dend = rms_grad(dz, residual, end)
        du, ddown = linear_grad(skip, u, down)
        dgu = _new(gu)
        C.glu_backward(du, gu, None, dgu, None, ctx.act)
        dh, dpair = linear_grad(dgu, h, pair)
        dhidden, dff = rms_grad(dh, hidden, ff_norm)
        merged = _add(dhidden, skip)
        da, dwo = linear_grad(merged, a.view_as(x), wo)
        dq, dk, dv = _new(q), _new(k), _new(v)
        tk_ops_bwd.attention_backward(da.view_as(a), q, k, v, a, lse, dq, dk, dv, causal=True)
        qg, dwq = linear_grad(unrotate(dq, cq, sq), f, wq)
        kg, dwk = linear_grad(unrotate(dk, ck, sk), f, wk)
        vg, dwv = linear_grad(dv.view(x.shape[0], -1), f, wv)
        dx, dn = rms_grad(_add(_add(qg, kg), vg), x, norm)
        return (_add(dx, merged), dn, dwq, dwk, dwv, dwo, dff, dpair, ddown, dend, dhead,
                None, None, None, None, None)


def decoder(params, tables, ids, act="silu", fp8=False):
    if fp8:
        return composed_decoder(params, tables, ids, act, fp8)
    return cross_entropy(_Body.apply(*params, *tables, act), ids)
