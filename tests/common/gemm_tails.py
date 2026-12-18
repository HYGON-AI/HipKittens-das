# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Public tail tests with real left guards even at storage_offset()==0."""
import itertools
from pathlib import Path
import torch
import tk_kernel

OFFSETS = (0, 1, 3, 7, 17)
EDGES = (63, 64, 65, 127, 128, 129)
STEPS = (1, 31, 32, 33, 63, 64, 65, 95, 96, 97)
EXTRA = [(1,1,1), (1,129,97), (129,1,65), (64,64,48), (65,63,35), (127,193,95),
         (193,127,97), (257,130,97), (1023,513,1025)]


class Guarded:
    def __init__(self, rows, cols, offset, poison, dtype):
        self.start = 32 + offset
        self.end = self.start + rows*cols
        # Cover a full padded row/column fringe even if a predicate is missing.
        size = self.end + 64*cols + 128
        self.raw = poison.repeat((size+3)//4)[:size]
        # Give the view its own storage origin 32 words into the same allocation.
        storage = self.raw.untyped_storage()[64:]
        self.data = torch.empty(0, device="cuda", dtype=dtype).set_(
            storage, offset, (rows, cols), (cols, 1))
        assert self.data.storage_offset() == offset and self.data.is_contiguous()
        assert self.data.data_ptr() == self.raw.data_ptr()+2*self.start
        self.left = self.raw[:self.start].clone()
        self.right = self.raw[self.end:].clone()

    def check(self):
        assert torch.equal(self.raw[:self.start], self.left)
        assert torch.equal(self.raw[self.end:], self.right)


def check(m, n, k, integer, poison, dtype):
    def sample(r):
        if integer:
            return torch.randint(-2, 3, (r,k), device="cuda").to(dtype)
        return torch.empty((r,k), device="cuda").uniform_(-1,1).to(dtype)
    x, y = sample(m), sample(n)
    ref = (x.float() @ y.float().T).to(dtype)
    for off in OFFSETS:
        a, b, c = (Guarded(r,s,off,poison,dtype) for r,s in ((m,k),(n,k),(m,n)))
        a.data.copy_(x)
        b.data.copy_(y)
        a0, b0 = a.raw.clone(), b.raw.clone()
        for fill in (float("nan"), -123.):
            c.data.fill_(fill)
            assert tk_kernel.dispatch_micro(a.data, b.data, c.data) is None
            # Check after each pass so the second cannot hide a clobbered guard.
            c.check()
            assert torch.equal(a.raw, a0) and torch.equal(b.raw, b0)
            bits = c.data.view(torch.int16)
            if fill == -123.:
                assert torch.equal(bits, first)
            else:
                first = bits.clone()
                assert c.data.isfinite().all()
                if integer:
                    assert torch.equal(bits, ref.view(torch.int16))
                else:
                    torch.testing.assert_close(c.data.float(), ref.float(), atol=1e-3,
                                               rtol=1e-3 if dtype == torch.float16 else 1e-2)
        print("PASS", m,n,k, "int" if integer else "random", off, "guards bits repeats")


def main(dtype):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    assert Path(tk_kernel.__file__).resolve() == (Path("build")/arch/"tk_kernel.so").resolve()
    torch.manual_seed(0)
    if dtype == torch.float16:
        torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        print(tk_kernel.__file__, "stream", stream.cuda_stream, "seed 0")
        # Signaling/quiet NaNs, +Inf and an ordinary finite sentinel.
        special = [0x7c01, 0x7e05, 0x7c00] if dtype == torch.float16 else [0x7f81, 0x7fc5, 0x7f80]
        poison = torch.tensor([*special, 0x5a5a], device="cuda", dtype=torch.int16)
        shapes = list(itertools.product(EDGES, EDGES, STEPS)) + EXTRA
        assert {(1,1,1), (63,64,32), (64,65,32), (64,64,31), (64,64,33),
                (65,63,35), (127,193,95), (193,127,97)} <= set(shapes)
        for shape in shapes:
            for mode in (False, True):
                try:
                    check(*shape, mode, poison, dtype)
                except Exception:
                    print("FAIL", shape, mode)
                    raise
    stream.synchronize()
    print("PASS shapes", len(shapes), "cases", len(shapes)*2*len(OFFSETS))
