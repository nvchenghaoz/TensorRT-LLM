"""IEEE fp32 arithmetic for the Triton kernels: round to nearest even, subnormals kept (no flush to zero).

Triton links libdevice in FTZ mode (nvvm-reflect-ftz = 1), so ``libdevice.add_rn`` / ``mul_rn`` / ``div_rn``
compile to ``add.rn.ftz.f32`` / ``mul.rn.ftz.f32`` / ``div.rn.ftz.f32`` and ``libdevice.rsqrt`` to
``rsqrt.approx.ftz.f32``: any subnormal operand or result (|v| < 2^-126) becomes zero, where torch's eager
kernels (the reference ops, nvcc without fast math) keep it. These helpers emit the non-FTZ instructions as
inline PTX, one instruction per element (no FMA contraction, each op one rounding):

  add_rn(a, b)   add.rn.f32
  mul_rn(a, b)   mul.rn.f32
  div_rn(a, b)   div.rn.f32 (IEEE division)
  rsqrt(a)       rsqrt.approx.f32, the instruction torch's rsqrtf compiles to (non-FTZ)

Arguments are fp32 tensors (or Python floats / fp32 scalars, broadcast as Triton broadcasts them).
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def add_rn(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def mul_rn(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def div_rn(a, b):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def rsqrt(a):
    return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [a], dtype=tl.float32,
                                     is_pure=True, pack=1)
