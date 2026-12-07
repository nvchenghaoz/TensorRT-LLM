# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm in one Triton launch, optionally with the next GEMM's MXFP8 activation written from the same registers.

Ported from the earlier sm_120 code's kernels/stream.py (rmsnorm "triton", rmsnorm_fp8_swz) through the
DeepSeek-V4.1-Flash-1017 SM120 ModelCore (its ``ops/linear/elementwise.py``, the RMSNorm half).

rmsnorm (one program per row, FP32 math, enable_fp_fusion=False):
  ss = sum(x*x) (tl.sum tree over the row; fixed by D alone, so a row's result does not depend on M),
  r = libdevice.rsqrt(ss * fp32(1/D) + fp32(eps)), y = bf16(w * (x * r)).
rmsnorm_fp8_swz: the same launch also writes quant.quant_act(y, swizzle=True)'s codes / scales from y's registers
  (bitwise rmsnorm then quant_act): the next GEMM's activation without a quantize launch.
No host syncs; allocations from shapes only (CUDA-graph safe).
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - older layout
    from triton.language.extra.cuda import libdevice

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
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    D,
    sx,
    so,
    inv_d,
    eps,
    BLOCK: tl.constexpr,
    q_ptr=None,
    e_ptr=None,
    M=0,
    KBP=0,
    SWZ: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    if SWZ:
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
    else:
        xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        _norm_row(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, eps, row)


def _inv(d: int) -> float:
    """torch's MeanOps factor for a last-dim mean: fl32(1/d)."""
    return float(np.float32(1.0) / np.float32(d))


def _eps(eps: float) -> float:
    return float(np.float32(eps))


def _warps(block: int) -> int:
    return 4 if block <= 1024 else (8 if block <= 4096 else 16)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """[M, D] BF16 (unit last stride, any row stride) -> rmsnorm(x) [M, D] BF16 contiguous."""
    t, d = x.shape
    out = torch.empty((t, d), dtype=x.dtype, device=x.device)
    if t == 0:
        return out
    block = triton.next_power_of_2(d)
    _rmsnorm_kernel[(t,)](
        x,
        weight,
        out,
        d,
        x.stride(0),
        d,
        _inv(d),
        _eps(eps),
        BLOCK=block,
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out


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
    _rmsnorm_kernel[(mp,)](
        x,
        weight,
        out,
        d,
        x.stride(0),
        d,
        _inv(d),
        _eps(eps),
        BLOCK=block,
        q_ptr=q,
        e_ptr=e,
        M=t,
        KBP=kbp,
        SWZ=True,
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out, q, e
