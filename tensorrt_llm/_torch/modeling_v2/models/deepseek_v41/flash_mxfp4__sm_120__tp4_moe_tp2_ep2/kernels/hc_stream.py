# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported from the old sm_120 stack's ops/mhc/czie_stream.py and czie_boundary.py (cz-inference-engine
# recipes/deepseek_v41/kernels/stream.py, boundary.py, hc_split.py); kept: TensorRT-LLM's arithmetic (ARITH_TRT) and
# a BF16 x (PROLOGUE 0); dropped: czie's arithmetic, the FP32 prologues, the RMSNorm/MXFP8 helpers and warm-up.
"""Hyper-Connection stream kernels of decode boundaries (Triton).

* `hc_post`: post update `h[k] = bf16(post[k] * x + sum_j comb[j, k] * r[j])`, TensorRT-LLM's expression
  (`mhcPostMappingKernel`: `post * x`, then `fma(comb[j][k], r[j], .)` for j = 0..3): bitwise `mhc_post_mapping`.
* `hc_pre_norm`: lagged collapse `bf16(fma(mix[j], h[j], .))` from 0, then RMSNorm as the mhc kernels' fast-math
  build computes it: `rsqrt.approx(fma(sumsq, rcp.approx(D), eps))`, `bf16((x * r) * w)`; the D-length sum of squares
  is a Triton tree (a reordered sum against the mhc kernels' thread / warp order).
* `post_norm`: both in one place, three launch forms of the same per-element op sequence (so the same bits): one
  program per row (`rows`), the split-row kernel (`split`: grid (T, S), the last CTA of a row to arrive runs the norm
  over a scratch row, no CTA waits on another, one self-resetting int32 counter per row), or `hc_post` then
  `hc_pre_norm` (`two`).
* `post_collapse`: the stream close, post update then `mHC.collapse`'s order (separate products,
  `((p0 + p1) + p2) + p3`, no FMA), no norm.

Every kernel launches with FMA contraction off (`enable_fp_fusion=False`); no host syncs.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

POST_BLOCK = 1024  # hc_post / post_collapse: grid (T, D / 1024), 4 warps


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k):
    """Post update of one row tile -> four FP32 accumulators (before the BF16 round): per output k,
    `post_k * x`, then `fma(comb_jk, r_j, .)` for j = 0..3."""
    rb = res_ptr + t * sr_t + offs
    cb = comb_ptr + t * sc_t
    pb = post_ptr + t * sp_t
    a0 = tl.load(pb).to(tl.float32) * xf  # fp fusion is off at every launch: a plain mul.rn
    a1 = tl.load(pb + sp_c).to(tl.float32) * xf
    a2 = tl.load(pb + 2 * sp_c).to(tl.float32) * xf
    a3 = tl.load(pb + 3 * sp_c).to(tl.float32) * xf
    for j in tl.static_range(4):
        rj = tl.load(rb + j * sr_c, mask=m, other=0.0).to(tl.float32)
        cj = cb + j * sc_j
        a0 = tl.fma(tl.load(cj).to(tl.float32), rj, a0)
        a1 = tl.fma(tl.load(cj + sc_k).to(tl.float32), rj, a1)
        a2 = tl.fma(tl.load(cj + 2 * sc_k).to(tl.float32), rj, a2)
        a3 = tl.fma(tl.load(cj + 3 * sc_k).to(tl.float32), rj, a3)
    return a0, a1, a2, a3


@triton.jit
def _collapse4_fma(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c):
    """Lagged collapse of four BF16 tiles: `fma(mix[j], h[j], .)` from 0 for j = 0..3 -> FP32 (before the round)."""
    mb = mix_ptr + t * sm_t
    f0 = h0.to(tl.float32)
    s = tl.fma(tl.load(mb).to(tl.float32), f0, tl.zeros_like(f0))
    s = tl.fma(tl.load(mb + sm_c).to(tl.float32), h1.to(tl.float32), s)
    s = tl.fma(tl.load(mb + 2 * sm_c).to(tl.float32), h2.to(tl.float32), s)
    s = tl.fma(tl.load(mb + 3 * sm_c).to(tl.float32), h3.to(tl.float32), s)
    return s


@triton.jit
def _collapse4_sum(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c):
    """`mHC.collapse`'s order: each product rounded on its own, `((0 + p0) + p1) + p2) + p3`, no FMA."""
    mb = mix_ptr + t * sm_t
    p0 = _mul(tl.load(mb).to(tl.float32), h0.to(tl.float32))
    p1 = _mul(tl.load(mb + sm_c).to(tl.float32), h1.to(tl.float32))
    p2 = _mul(tl.load(mb + 2 * sm_c).to(tl.float32), h2.to(tl.float32))
    p3 = _mul(tl.load(mb + 3 * sm_c).to(tl.float32), h3.to(tl.float32))
    z = _add(p0, tl.zeros_like(p0))
    return _add(_add(_add(z, p1), p2), p3)


@triton.jit
def _norm_store(xf, w_ptr, out_ptr, offs, m, d_f, eps):
    """RMSNorm of one full row `xf [BLOCK]` (masked lanes 0) -> BF16 at `out_ptr + offs`: the mhc kernels'
    `rsqrt.approx(fma(sumsq, rcp.approx(D), eps))` and `bf16((x * r) * w)`."""
    ss = tl.sum(xf * xf, axis=0)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    rcp = _rcp_approx(tl.full([1], 0.0, tl.float32) + d_f)
    arg = tl.fma(tl.full([1], 0.0, tl.float32) + ss, rcp, tl.full([1], 0.0, tl.float32) + eps)
    r = tl.math.rsqrt(arg)
    tl.store(out_ptr + offs, ((xf * r) * w).to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3):
    hb = h_ptr + t * sh_t + offs
    h0 = a0.to(tl.bfloat16)
    tl.store(hb, h0, mask=m)
    h1 = a1.to(tl.bfloat16)
    tl.store(hb + sh_c, h1, mask=m)
    h2 = a2.to(tl.bfloat16)
    tl.store(hb + 2 * sh_c, h2, mask=m)
    h3 = a3.to(tl.bfloat16)
    tl.store(hb + 3 * sh_c, h3, mask=m)
    return h0, h1, h2, h3


@triton.jit
def _hc_post_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr, D, sx, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k, so_t, so_c,
    BLOCK: tl.constexpr,
):  # fmt: skip
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    xf = tl.load(x_ptr + t * sx + offs, mask=m, other=0.0).to(tl.float32)
    a0, a1, a2, a3 = _post4(
        xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k
    )
    _store4(out_ptr, t, offs, m, so_t, so_c, a0, a1, a2, a3)


@triton.jit
def _hc_pre_norm_kernel(
    h_ptr, mix_ptr, w_ptr, out_ptr, D, sh_t, sh_c, sm_t, sm_c, so, d_f, eps, BLOCK: tl.constexpr,
):  # fmt: skip
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    hb = h_ptr + t * sh_t + offs
    h0 = tl.load(hb, mask=m, other=0.0)
    h1 = tl.load(hb + sh_c, mask=m, other=0.0)
    h2 = tl.load(hb + 2 * sh_c, mask=m, other=0.0)
    h3 = tl.load(hb + 3 * sh_c, mask=m, other=0.0)
    xf = _collapse4_fma(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c).to(tl.bfloat16).to(tl.float32)
    _norm_store(xf, w_ptr, out_ptr + t * so, offs, m, d_f, eps)


@triton.jit
def _hc_post_norm_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, w_ptr, h_ptr, y_ptr, D, sx, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j,
    sc_k, sm_t, sm_c, sh_t, sh_c, sy, d_f, eps, BLOCK: tl.constexpr,
):  # fmt: skip
    """One program per row: post update (h stored), BF16 collapse, norm (y stored)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    xf = tl.load(x_ptr + t * sx + offs, mask=m, other=0.0).to(tl.float32)
    a0, a1, a2, a3 = _post4(
        xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k
    )
    h0, h1, h2, h3 = _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3)
    # masked lanes: h is 0 there, so the collapse is 0 (only its sign can differ; the square hides it)
    xf2 = _collapse4_fma(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c).to(tl.bfloat16).to(tl.float32)
    _norm_store(xf2, w_ptr, y_ptr + t * sy, offs, m, d_f, eps)


@triton.jit
def _hc_split_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, w_ptr, h_ptr, y_ptr, xp_ptr, cnt_ptr, D, sx, sr_t, sr_c, sp_t,
    sp_c, sc_t, sc_j, sc_k, sm_t, sm_c, sh_t, sh_c, sy, sxp, d_f, eps, S: tl.constexpr, BC: tl.constexpr,
    BLOCK: tl.constexpr, PDL_TRIGGER_ENTRY: tl.constexpr,
):  # fmt: skip
    """CTA (t, s) owns columns [s * BC, (s + 1) * BC) of row t; the row's last arriver runs the norm."""
    if PDL_TRIGGER_ENTRY:
        # trigger only, no attribute / wait (the predecessor is the cross-GPU all-reduce); the dependent's own
        # entry wait still blocks until this whole grid completed. No CTA here spins.
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BC + tl.arange(0, BC)
    m = offs < D
    xf = tl.load(x_ptr + t * sx + offs, mask=m, other=0.0).to(tl.float32)
    a0, a1, a2, a3 = _post4(
        xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k
    )
    h0, h1, h2, h3 = _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3)
    xpb = _collapse4_fma(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c).to(tl.bfloat16)
    tl.store(xp_ptr + t * sxp + offs, xpb, mask=m)
    # arrive: every store of this CTA is before the barrier; the acq_rel add releases them
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + t, 1, sem="acq_rel", scope="gpu")
    if old == S - 1:
        full = tl.arange(0, BLOCK)
        fm = full < D
        xr = tl.load(xp_ptr + t * sxp + full, mask=fm, other=0.0, cache_modifier=".cg").to(
            tl.float32
        )
        _norm_store(xr, w_ptr, y_ptr + t * sy, full, fm, d_f, eps)
        tl.store(cnt_ptr + t, 0)


@triton.jit
def _post_collapse_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, out_ptr, D, sx, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k, sm_t,
    sm_c, so, BLOCK: tl.constexpr,
):  # fmt: skip
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    xf = tl.load(x_ptr + t * sx + offs, mask=m, other=0.0).to(tl.float32)
    a0, a1, a2, a3 = _post4(
        xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k
    )
    s = _collapse4_sum(a0.to(tl.bfloat16), a1.to(tl.bfloat16), a2.to(tl.bfloat16), a3.to(tl.bfloat16), mix_ptr, t,
                       sm_t, sm_c)  # fmt: skip
    tl.store(out_ptr + t * so + offs, s.to(tl.bfloat16), mask=m)


# ---- host ------------------------------------------------------------------------------------------------------


def _eps(eps: float) -> float:
    return float(np.float32(eps))


def _warps(block: int) -> int:
    return 4 if block <= 1024 else (8 if block <= 4096 else 16)


def split_cfg(t: int, d: int):
    """`(S, BC)` of the split-row form for `t` rows of width `d` (S = 10 CTAs a row up to 16 rows, else 5), or None
    when `D / S` is not a power of two."""
    s = 10 if t <= 16 else 5
    if d % s or (d // s) & (d // s - 1):
        return None
    return s, d // s


def hc_post(x, residual, post, comb) -> torch.Tensor:
    """Post update `[T, 4, D]` BF16 of x [T, D] BF16, residual [T, 4, D] BF16, post [T, 4], comb [T, 4, 4] FP32."""
    t, hc, d = residual.shape
    out = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device)
    _hc_post_kernel[(t, triton.cdiv(d, POST_BLOCK))](
        x, residual, post, comb, out, d, x.stride(0), residual.stride(0), residual.stride(1), post.stride(0),
        post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2), out.stride(0), out.stride(1),
        BLOCK=POST_BLOCK, num_warps=4, enable_fp_fusion=False,
    )  # fmt: skip
    return out


def hc_pre_norm(h, mix, weight, eps: float) -> torch.Tensor:
    """`rmsnorm(bf16(collapse(h, mix)), weight, eps)`: h [T, 4, D] BF16, mix [T, 4] FP32 -> [T, D] BF16."""
    t, _, d = h.shape
    out = torch.empty(t, d, dtype=torch.bfloat16, device=h.device)
    block = triton.next_power_of_2(d)
    _hc_pre_norm_kernel[(t,)](
        h, mix, weight, out, d, h.stride(0), h.stride(1), mix.stride(0), mix.stride(1), out.stride(0), float(d),
        _eps(eps), BLOCK=block, num_warps=_warps(block), enable_fp_fusion=False,
    )  # fmt: skip
    return out


def post_norm_rows(x, residual, post, comb, pre, w, eps: float):
    """`(h, y)`: one program per row."""
    t, hc, d = residual.shape
    h = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device)
    y = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    block = triton.next_power_of_2(d)
    _hc_post_norm_kernel[(t,)](
        x, residual, post, comb, pre, w, h, y, d, x.stride(0), residual.stride(0), residual.stride(1),
        post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2), pre.stride(0),
        pre.stride(1), h.stride(0), h.stride(1), y.stride(0), float(d), _eps(eps), BLOCK=block,
        num_warps=_warps(block), enable_fp_fusion=False,
    )  # fmt: skip
    return h, y


def post_norm_split(x, residual, post, comb, pre, w, eps: float, counters, trigger: bool):
    """`(h, y)`: the split-row kernel (`split_cfg(T, D)` must not be None; `counters` int32 [>= T], zero)."""
    t, hc, d = residual.shape
    sp, bc = split_cfg(t, d)
    h = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device)
    y = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    xp = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    block = triton.next_power_of_2(d)
    _hc_split_kernel[(t, sp)](
        x, residual, post, comb, pre, w, h, y, xp, counters, d, x.stride(0), residual.stride(0), residual.stride(1),
        post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2), pre.stride(0),
        pre.stride(1), h.stride(0), h.stride(1), y.stride(0), xp.stride(0), float(d), _eps(eps), S=sp, BC=bc,
        BLOCK=block, PDL_TRIGGER_ENTRY=bool(trigger), num_warps=_warps(block), enable_fp_fusion=False,
    )  # fmt: skip
    return h, y


def post_collapse(x, residual, post, comb, pre) -> torch.Tensor:
    """The stream close `[T, D]` BF16: post update then `mHC.collapse(h, pre)`'s order, no norm."""
    t, _, d = residual.shape
    out = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    _post_collapse_kernel[(t, triton.cdiv(d, POST_BLOCK))](
        x, residual, post, comb, pre, out, d, x.stride(0), residual.stride(0), residual.stride(1), post.stride(0),
        post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2), pre.stride(0), pre.stride(1),
        out.stride(0), BLOCK=POST_BLOCK, num_warps=4, enable_fp_fusion=False,
    )  # fmt: skip
    return out
