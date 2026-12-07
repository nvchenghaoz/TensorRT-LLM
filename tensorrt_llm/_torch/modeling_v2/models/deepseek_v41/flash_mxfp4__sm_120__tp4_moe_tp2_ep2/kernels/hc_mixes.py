# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported from the old sm_120 stack's ops/mhc/czie_hc_mixes.py (cz-inference-engine recipes/deepseek_v41/kernels/hc.py:
# hc_front, _hc_tail_kernel, the lane Sinkhorn); kept: the shipped front MODE 1; dropped: MODEs 0 / 2, the module-level
# weight caches (the split is a load-time argument), the env PDL read and the test-only Sinkhorn launcher.
"""Hyper-Connection coefficients of a materialized stream in two launches.

Front, grid (row blocks, K splits): reads h [M, 4, D] BF16 once and accumulates in FP32 `proj = h @ fn^T` and
`sumsq = sum h*h`, with fn held as an exact 3-way BF16 split `fn = hi + mid + lo` (each BF16; h is BF16, so every
tensor-core product is exact and only the FP32 accumulation rounds); the hi part's dot runs in a fresh accumulator per
BK chunk added with an IEEE add (the MMA's internal accumulation truncates). Partials [S, M, 32] (cols 0..23 proj,
col 24 sumsq), plain stores.
Tail, 16 lanes per token: sums the S partials in fixed order, `r = rsqrt(sumsq / K + norm_eps)`, the scale / base
affines, `pre = sigmoid + eps`, `post = post_mult * sigmoid`, softmax over each row of 4 (warp shuffles), then the
Sinkhorn: `comb = softmax + eps`, column normalize, then `iters - 1` (row, column) passes, every division `div_rn`.
Row sums use the xor tree `(a + c) + (b + d)`, column sums `((a + b) + c) + d`.

PDL (from `pdl` and at most `TAIL_PDL_MAX_T` rows): the front triggers its dependents at entry, the tail launches with
the programmatic attribute and waits first thing; the tail's wait still blocks until the whole front grid completed.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

HC = 4
NMIX = (2 + HC) * HC  # 24
NPAD = 32  # the split weight's padded column count
_NSS = NMIX  # partials column holding the sum of squares
TAIL_PDL_MAX_T = (
    32  # PDL front -> tail on decode rows only (front grid ceil(T / BM) x 160 CTAs: one wave)
)


# Lane-parallel Sinkhorn: 16 lanes per token, lane 4i + j holds comb[i][j]. A 1-D block of exactly 32 * num_warps
# elements has one element per thread, so a token's 16 entries sit in lanes 16 * (t % 2) .. 16 * (t % 2) + 15 of one
# warp.
@triton.jit
def _shfl_xor1(x):
    y = tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;",
        "=r,r",
        [x.to(tl.int32, bitcast=True)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _shfl_xor2(x):
    y = tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, 2, 0x1f, 0xffffffff;",
        "=r,r",
        [x.to(tl.int32, bitcast=True)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _shfl_idx(x, src):
    y = tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        [x.to(tl.int32, bitcast=True), src],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _rowsum4(c):
    u = c + _shfl_xor2(c)
    return u + _shfl_xor1(u)


@triton.jit
def _colsum4(c, src0):
    v0 = _shfl_idx(c, src0)
    v1 = _shfl_idx(c, src0 + 4)
    v2 = _shfl_idx(c, src0 + 8)
    v3 = _shfl_idx(c, src0 + 12)
    return ((v0 + v1) + v2) + v3


@triton.jit
def _sinkhorn_lanes(c, lane, eps, ITERS):
    """c = softmax + eps in the 16-lane layout -> Sinkhorn-normalized comb (same layout)."""
    src0 = lane & 19  # token base (lane & 16) + column (lane & 3)
    c = tl.math.div_rn(c, _colsum4(c, src0) + eps)
    for _ in range(ITERS - 1):
        c = tl.math.div_rn(c, _rowsum4(c) + eps)
        c = tl.math.div_rn(c, _colsum4(c, src0) + eps)
    return c


@triton.jit
def _hc_front_kernel(
    h_ptr, w_ptr, p_ptr, M, stride_h, zero, K: tl.constexpr, NSS: tl.constexpr, BM: tl.constexpr,
    BK: tl.constexpr, TPS: tl.constexpr, PDL_TRIGGER_ENTRY: tl.constexpr,
):  # fmt: skip
    """3-way BF16 tensor-core dots; the hi part's dot in a fresh accumulator per BK chunk, added with an IEEE add.
    PDL_TRIGGER_ENTRY: trigger only, at entry (no attribute, no wait); the PDL-launched tail's wait still blocks until
    this grid completed."""
    if PDL_TRIGGER_ENTRY:
        tl.extra.cuda.gdc_launch_dependents()
    pid_m = tl.program_id(0)
    s = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rm = rows < M
    n = tl.arange(0, 32)
    kk = tl.arange(0, BK)
    acc_h = tl.zeros([BM, 32], dtype=tl.float32)
    acc_l = tl.zeros([BM, 32], dtype=tl.float32)
    zacc = tl.full([BM, 32], zero, dtype=tl.float32)  # runtime zero: keeps the add out of the MMA
    ss = tl.zeros([BM], dtype=tl.float32)
    hrow = h_ptr + rows.to(tl.int64)[:, None] * stride_h
    for it in range(TPS):
        k = (s * TPS + it) * BK + kk
        a = tl.load(hrow + k[None, :], mask=rm[:, None], other=0.0)
        af = a.to(tl.float32)
        ss += tl.sum(af * af, axis=1)
        wp = w_ptr + k[:, None] * 32 + n[None, :]
        bh = tl.load(wp)
        bm = tl.load(wp + K * 32)
        bl = tl.load(wp + 2 * K * 32)
        acc_h = acc_h + tl.dot(a, bh, zacc)
        acc_l = tl.dot(a, bm, acc_l)
        acc_l = tl.dot(a, bl, acc_l)
    out = acc_h + acc_l
    out = tl.where(n[None, :] == NSS, ss[:, None], out)
    tl.store(p_ptr + (s * M + rows.to(tl.int64))[:, None] * 32 + n[None, :], out, mask=rm[:, None])


@triton.jit
def _hc_tail_kernel(
    p_ptr, sc_ptr, b_ptr, pre_ptr, post_ptr, comb_ptr, T, kf, norm_eps, eps, post_mult, ITERS, S: tl.constexpr,
    NSS: tl.constexpr, NL: tl.constexpr, USE_PDL: tl.constexpr,
):  # fmt: skip
    if USE_PDL:
        gdc_wait_with_memory_clobber()  # first statement, every program
    g = tl.program_id(0) * NL + tl.arange(0, NL)
    lane = tl.arange(0, NL) % 32
    t = g // 16
    e = g % 16
    valid = t < T
    pm = valid & (e < 8)
    rowp = p_ptr + t.to(tl.int64) * 32
    v = tl.load(rowp + 8 + e, mask=valid, other=0.0)
    ss = tl.load(rowp + NSS, mask=valid, other=1.0)
    pp = tl.load(rowp + e, mask=pm, other=0.0)
    for s in tl.static_range(1, S):
        q = rowp + s * T * 32
        v += tl.load(q + 8 + e, mask=valid, other=0.0)
        ss += tl.load(q + NSS, mask=valid, other=0.0)
        pp += tl.load(q + e, mask=pm, other=0.0)
    r = libdevice.rsqrt(ss / kf + norm_eps)
    # comb logits -> softmax over the row's 4 lanes
    z = (v * r) * tl.load(sc_ptr + 2) + tl.load(b_ptr + 8 + e)
    mx = tl.maximum(z, _shfl_xor1(z))
    mx = tl.maximum(mx, _shfl_xor2(mx))
    ex = libdevice.exp(z - mx)
    den = ex + _shfl_xor1(ex)
    den = den + _shfl_xor2(den)
    c = tl.math.div_rn(ex, den) + eps
    c = _sinkhorn_lanes(c, lane, eps, ITERS)
    tl.store(comb_ptr + g, c, mask=valid)
    # pre (lanes 0..3) / post (lanes 4..7)
    y = (pp * r) * tl.load(sc_ptr + e // 4, mask=pm, other=0.0) + tl.load(
        b_ptr + e, mask=pm, other=0.0
    )
    sg = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-y))
    tl.store(pre_ptr + t * 4 + e, sg + eps, mask=valid & (e < 4))
    tl.store(post_ptr + t * 4 + (e - 4), post_mult * sg, mask=pm & (e >= 4))


def lanes_warps(t: int) -> int:
    return 1 if t <= 16 else (2 if t <= 128 else 4)


def split_weight(fn: torch.Tensor) -> torch.Tensor:
    """fn [24, K] FP32 -> [3, K, 32] BF16 (hi, mid, lo; columns 24..31 zero): fn's exact 3-way BF16 split."""
    w = fn.float()
    parts = []
    for _ in range(3):
        p = w.to(torch.bfloat16)
        parts.append(p)
        w = w - p.float()
    out = torch.zeros(3, fn.shape[1], NPAD, dtype=torch.bfloat16, device=fn.device)
    out[:, :, : fn.shape[0]] = torch.stack(parts).transpose(1, 2)
    return out


def front_cfg(m: int, k: int) -> tuple:
    """`(BM, BK, splits, num_warps, num_stages)` from shapes only (the cz-inference-engine graph-replay sweep: decode
    wants ~160 short K splits; large M wants 128-row blocks and ~2 programs per SM)."""
    if m <= 128:
        bm, bk, s, nw = (16 if m <= 16 else 32 if m <= 32 else 64), 128, 160, 4
    else:
        bm, bk, nw = 128, 64, 8
        rb = triton.cdiv(m, bm)
        s = 1
        for d in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 160):
            if rb * d <= 400:
                s = d
    tiles = k // bk
    while tiles % s:
        s -= 1
    return bm, bk, s, nw, 2


def hc_mixes(
    h, fn_split, scale, base, norm_eps: float, iters: int, eps: float, post_mult: float, pdl: bool
):
    """`(pre [M, 4], post [M, 4], comb [M, 4, 4])` FP32 of the stream h [M, 4, D] BF16 (module docstring)."""
    t, k = h.shape[0], h.shape[1] * h.shape[2]
    use_pdl = bool(pdl) and 0 < t <= TAIL_PDL_MAX_T
    bm, bk, s, nw, ns = front_cfg(t, k)
    part = torch.empty(s, t, 32, dtype=torch.float32, device=h.device)
    _hc_front_kernel[(triton.cdiv(t, bm), s)](
        h, fn_split, part, t, h.stride(0), 0.0, K=k, NSS=_NSS, BM=bm, BK=bk, TPS=k // bk // s,
        PDL_TRIGGER_ENTRY=use_pdl, num_warps=nw, num_stages=ns,
    )  # fmt: skip
    pre = torch.empty(t, 4, dtype=torch.float32, device=h.device)
    post = torch.empty(t, 4, dtype=torch.float32, device=h.device)
    comb = torch.empty(t, 4, 4, dtype=torch.float32, device=h.device)
    tw = lanes_warps(t)
    nl = 32 * tw
    _hc_tail_kernel[(triton.cdiv(t * 16, nl),)](
        part, scale, base, pre, post, comb, t, float(k), float(norm_eps), float(eps), float(post_mult), int(iters),
        S=s, NSS=_NSS, NL=nl, USE_PDL=use_pdl, num_warps=tw, enable_fp_fusion=False, launch_pdl=use_pdl,
    )  # fmt: skip
    return pre, post, comb
