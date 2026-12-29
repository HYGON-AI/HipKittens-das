# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""One pre-norm causal GQA decoder with explicit residual gradient merges."""

import torch
import tk_ops
import tk_ops_bwd
from training import _add, _new, linear, fp8_linear, swiglu, geglu, cross_entropy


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


def decoder(params, tables, ids, act="silu", fp8=False):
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
