# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Differentiable interfaces to the caller-allocated training kernels."""

import torch
import tk_train as C


def _new(x, shape=None, dtype=None):
    return torch.empty(x.shape if shape is None else shape, device=x.device, dtype=dtype or x.dtype)


def _dense(x):
    if x.is_contiguous():
        return x
    if all(s == 0 or n == 1 for s, n in zip(x.stride(), x.shape)):
        v = x.as_strided((1,), (1,))
        y = _new(x)
        if x.dtype == torch.float32:
            C.expand_loss(v, None, y.view(-1))
        else:
            C.combine(v, None, y)
        return y
    raise ValueError("gradient must be contiguous or a scalar broadcast")


def _mm(a, b, op, scales=None, dtype=None):
    m = a.shape[-1 if op[0] == "T" else -2]
    n = b.shape[-2 if op[1] == "T" else -1]
    y = _new(a, (*a.shape[:-2], m, n), dtype)
    if scales is None:
        C.gemm(a, b, y, op)
    else:
        C.gemm_fp8(a, b, y, *scales[:2], op, scales[2])
    return y


def _add(a, b):
    y = _new(a)
    C.combine(a, b, y)
    return y


def _sum(a, shape):
    y = _new(a, shape)
    C.combine(a, None, y)
    return y


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        if weight.ndim != 2 or (bias is not None and bias.shape != (weight.shape[0],)):
            raise ValueError("expected weight [N,K] and optional bias [N]")
        ctx.save_for_backward(x, weight)
        ctx.bias = bias is not None
        y = _mm(x.view(-1, x.shape[-1]), weight, "NT")
        return (_add(y, bias) if ctx.bias else y).view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        d = _dense(grad).view(-1, w.shape[0])
        dx = _mm(d, w, "NN").view_as(x)
        dw = _mm(d, x.view(-1, x.shape[-1]), "TN")
        db = _sum(d, (w.shape[0],)) if ctx.bias else None
        return (dx, dw, db)[:len(ctx.needs_input_grad)]


class BMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, mode="NN"):
        if a.ndim != 3 or b.ndim != 3 or mode not in ("NT", "NN", "TN", "TT"):
            raise ValueError("expected two batches and a valid transpose pair")
        size = max(a.shape[0], b.shape[0])
        ctx.reduce_a, ctx.reduce_b = (u.shape[0] != size for u in (a, b))
        if ctx.reduce_a:
            a = a.expand(size, -1, -1)
        if ctx.reduce_b:
            b = b.expand(size, -1, -1)
        ctx.save_for_backward(a, b)
        ctx.mode = mode
        return _mm(a, b, mode)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        l, r = ctx.mode
        g = _dense(grad)
        flip = {"N": "T", "T": "N"}
        da = _mm(g, b, "N" + flip[r]) if l == "N" else _mm(b, g, r + "T")
        db = _mm(a, g, flip[l] + "N") if r == "N" else _mm(g, a, "T" + l)
        if ctx.reduce_a:
            da = _sum(da, a.shape[1:]).unsqueeze(0)
        if ctx.reduce_b:
            db = _sum(db, b.shape[1:]).unsqueeze(0)
        return (da, db, None)[:len(ctx.needs_input_grad)]


def _gate(ctx, gate, up, act):
    ctx.save_for_backward(gate, up)
    ctx.act = act
    width = gate.shape[-1] if up is not None else gate.shape[-1] // 2
    out = _new(gate, (*gate.shape[:-1], width))
    C.glu(gate, up, out, act)
    return out


def _gate_grad(ctx, grad):
    a, b = ctx.saved_tensors
    da = _new(a)
    db = _new(b) if b is not None else None
    C.glu_backward(_dense(grad), a, b, da, db, ctx.act)
    return (da, db, None)[:len(ctx.needs_input_grad)]


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up=None):
        return _gate(ctx, gate, up, "silu")

    backward = staticmethod(_gate_grad)


class GeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up=None, approximate="none"):
        if approximate not in ("none", "tanh"):
            raise ValueError("expected none or tanh")
        return _gate(ctx, gate, up, approximate)

    backward = staticmethod(_gate_grad)


class CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, reduction="mean", ignore_index=-100, label_smoothing=0., z_loss=0.):
        ctx.opt = ignore_index, label_smoothing, z_loss
        lse = _new(target, dtype=torch.float32)
        loss = _new(lse)
        C.cross_entropy(x, target, loss, lse, *ctx.opt)
        divisor = None
        if reduction != "none":
            if reduction not in ("sum", "mean"):
                raise ValueError("expected sum, mean or none")
            value, divisor = _new(loss, (1,)), _new(loss, (1,))
            C.reduce_loss(loss, target, x.shape[1], ignore_index, value, divisor, reduction == "mean")
            loss = value.view(())
        ctx.save_for_backward(x, target, lse, divisor)
        return loss

    @staticmethod
    def backward(ctx, grad):
        x, ids, lse, divisor = ctx.saved_tensors
        if divisor is not None:
            w = _new(lse)
            C.expand_loss(grad.view(1), divisor, w)
        else:
            w = _dense(grad)
        dx = _new(x)
        C.cross_entropy_backward(w, x, ids, lse, dx, *ctx.opt)
        return (dx, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def quantize(x, dtype, group="B128", known_scale=None):
    m, n = x.shape
    y, yt = _new(x, dtype=dtype), _new(x, (n, m), dtype)
    s = _new(x, (m, (n + 127) // 128) if group == "B128" else (1,), torch.float32)
    st = _new(x, (n, (m + 127) // 128) if group == "B128" else (1,), torch.float32)
    C.quantize_transpose_fp8(x, y, yt, s, st, group, known_scale)
    return y, yt, s, st


class FP8Linear(torch.autograd.Function):
    """E4 inputs and E5 gradients. Block scales follow the reduction axis."""

    @staticmethod
    def forward(ctx, x, weight, group="T"):
        if x.dtype != weight.dtype or weight.ndim != 2:
            raise ValueError("expected matching activations and a matrix weight")
        a, at, s, st = quantize(x.view(-1, x.shape[-1]), torch.float8_e4m3fn, group)
        b, bt, u, ut = quantize(weight, torch.float8_e4m3fn, group)
        ctx.block = group == "B128"
        ctx.save_for_backward(*((at, bt, st, ut) if ctx.block else (a, b, s, u)))
        ctx.shape, ctx.dtype = x.shape, x.dtype
        return _mm(a, b, "NT", (s, u, group), x.dtype).view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        a, b, s, u = ctx.saved_tensors
        g = _dense(grad).view(-1, grad.shape[-1])
        group = "B128" if ctx.block else "T"
        d, dt, v, vt = quantize(g, torch.float8_e5m2, group)
        if ctx.block:
            dx = _mm(d, b, "NT", (v, u, group), ctx.dtype)
            dw = _mm(dt, a, "NT", (vt, s, group), ctx.dtype)
        else:
            dx = _mm(d, b, "NN", (v, u, group), ctx.dtype)
            dw = _mm(d, a, "TN", (v, s, group), ctx.dtype)
        return (dx.view(ctx.shape), dw, None)[:len(ctx.needs_input_grad)]


linear = Linear.apply
bmm = BMM.apply
swiglu = SwiGLU.apply
geglu = GeGLU.apply
cross_entropy = CrossEntropyLoss.apply
fp8_linear = FP8Linear.apply
