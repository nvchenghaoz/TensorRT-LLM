# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm with the next GEMM's MXFP8 activation written from the same registers, in one Triton launch, and the
per-row RMSNorm (`_norm_row`) that splitk's reduce + norm epilogue shares.

The norm (one program per row, FP32 math, enable_fp_fusion=False):
  ss = sum(x*x) (tl.sum tree over the row; fixed by D alone, so a row's result does not depend on M),
  r = libdevice.rsqrt(ss * fp32(1/D) + fp32(eps)), y = bf16(w * (x * r)).
rmsnorm_fp8_swz: the norm's launch also writes quant.quant_act(y, swizzle=True)'s codes / scales from y's registers
  (bitwise the norm then quant_act): the next GEMM's activation without a quantize launch.
No host syncs; allocations from shapes only (CUDA-graph safe).
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .quant import _INV_FP8_MAX, _pow2_ceil_exp


@triton.jit
def _swz_scale_offs(r, kb, KBP):
    """Flat offset of scale entry (row r, 32-block kb) in mm_mxfp8's padded 128x4 interleaved layout:
    quant._fp8_quant_kernel's SWIZZLE expression, unchanged."""
    return (
        (r // 128) * (KBP * 128) + (kb // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + kb % 4
    )


@triton.jit
def _fp8_swz_epi(yf, offs, m, q_ptr, e_ptr, KB, row, KBP):
    """quant_act(y, swizzle=True) of one row tile: yf is the row's stored BF16 y widened to FP32, offs its absolute
    columns (a 32-aligned tile; masked columns are 0); codes at q_ptr + offs (q_ptr = the row's start), the E8M0
    bytes at row ``row`` of the flat padded [MP * KBP] layout (e_ptr = its base); entries kb in [KB, KBP) are 0."""
    x = tl.reshape(yf, (yf.shape[0] // 32, 32))
    o2 = tl.reshape(offs, (yf.shape[0] // 32, 32))
    m2 = tl.reshape(m, (yf.shape[0] // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(q_ptr + o2, q.to(tl.float8e4nv), mask=m2)
    kb = tl.min(o2, axis=1) // 32
    so = _swz_scale_offs(row, kb, KBP)
    tl.store(e_ptr + so, tl.where(kb < KB, e, 0).to(tl.uint8), mask=kb < KBP)


@triton.jit
def _norm_row(
    xf,
    w_ptr,
    out_ptr,
    offs,
    m,
    inv_d,
    eps,
    row,
    q_ptr=None,
    e_ptr=None,
    KB=0,
    SWZ: tl.constexpr = False,
    KBP=0,
):
    ss = tl.sum(xf * xf, axis=0)
    r = libdevice.rsqrt(ss * inv_d + eps)
    xn = xf * r
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    yb = (w * xn).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, yb, mask=m)
    if SWZ:
        _fp8_swz_epi(yb.to(tl.float32), offs, m, q_ptr, e_ptr, KB, row, KBP)


@triton.jit
def _rmsnorm_fp8_swz_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    D,
    sx,
    so,
    inv_d,
    eps,
    q_ptr,
    e_ptr,
    M,
    KBP,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    # grid = the scale layout's padded rows MP: rows >= M only write their zero scale entries
    if row < M:
        xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        _norm_row(
            xf,
            w_ptr,
            out_ptr + row * so,
            offs,
            m,
            inv_d,
            eps,
            row,
            q_ptr + row * D,
            e_ptr,
            D // 32,
            True,
            KBP,
        )
    else:
        kb = tl.arange(0, BLOCK // 32)
        tl.store(
            e_ptr + _swz_scale_offs(row, kb, KBP), tl.zeros_like(kb).to(tl.uint8), mask=kb < KBP
        )


def _inv(d: int) -> float:
    """torch's MeanOps factor for a last-dim mean: fl32(1/d)."""
    return float(np.float32(1.0) / np.float32(d))


def _eps(eps: float) -> float:
    return float(np.float32(eps))


def _warps(block: int) -> int:
    return 4 if block <= 1024 else (8 if block <= 4096 else 16)


def rmsnorm_fp8_swz(x: torch.Tensor, weight: torch.Tensor, eps: float):
    """rmsnorm(x) plus quant_act(y, swizzle=True) from the same registers -> (y BF16 [M, D], codes E4M3 [M, D],
    scales uint8 [MP * KBP] zero-padded), bitwise rmsnorm then quant_act. ``x`` BF16 [M, D] contiguous, D % 32 == 0,
    D // 32 rounded up to 4 fits next_power_of_2(D) // 32."""
    t, d = x.shape
    block = triton.next_power_of_2(d)
    kb = d // 32
    mp, kbp = (t + 127) // 128 * 128, (kb + 3) // 4 * 4
    out = torch.empty(t, d, dtype=x.dtype, device=x.device)
    q = torch.empty(t, d, dtype=torch.float8_e4m3fn, device=x.device)
    e = torch.empty(mp * kbp, dtype=torch.uint8, device=x.device)
    _rmsnorm_fp8_swz_kernel[(mp,)](
        x,
        weight,
        out,
        d,
        x.stride(0),
        d,
        _inv(d),
        _eps(eps),
        q,
        e,
        t,
        kbp,
        BLOCK=block,
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out, q, e
