# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grouped wo_a with o's FP8 quantization in its prologue (ported from the earlier sm_120 code through the
DeepSeek-V4.1-Flash-1017 SM120 ModelCore's ``ops/linear/wo_a_smallm.py``; the debug dumps and the mid-T fold, off
there, are not here).

  o [T, G, Din] BF16 (the attention output AFTER the inverse RoPE), wo_a W [G*R, Din] E4M3 with RAW 32x32 UE8M0
  block scales [G*R/32, Din/32], block-diagonal over the G groups -> [T, G*R] BF16 CONTIGUOUS (wo_b's input as is).

T <= MAX_M (32): one Triton split-K GEMM over all G*R output rows in ONE launch: a CTA's N tile n0 belongs to group
g = n0 // R and reads o[:, g, :] (row stride G*Din, column offset g*Din), K = Din; o is quantized per 1x32 block in
the prologue. The split-K partials are summed in fixed index order: at BM = 16 (T <= 16) by the last CTA of each tile
in the same launch (splitk's fold and counters); at BM = 32 by splitk._splitk_reduce_kernel.
MAX_M < T < MID_MAX_T: quant.quant_act(o) once, then the same kernel on the native block-scaled MMA reading those
codes (QIN), + the reduce launch at SPLIT > 1 (MID_TUNED).
No float atomics: the result does not depend on CTA scheduling or concurrent streams.

Numerics (wo_a(act_qdq_fp8(o)) summed in another order): o's 1x32 quantization is quant_act's (amax clamp 1e-4,
UE8M0 ceiling scale, E4M3 RNE); every tensor-core product is exact; FP32 accumulation, one BF16 rounding.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import counters as _counters
from . import splitk as _sk
from .mx_kstep import _mx_kstep, _mx_quant_tile, _mx_w_tile
from .quant import _INV_FP8_MAX, _pow2_ceil_exp, quant_act
from .splitk import _pf_weights, _splitk_reduce_kernel, _wsub

MAX_M = 32
MID_MAX_T = 1024


@triton.jit
def _wo_a_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    p_ptr,
    o_ptr,
    qs_ptr,
    c_ptr,
    M,
    N,
    K,
    XS,
    R,
    WSK,
    k_per_split,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ONE: tl.constexpr,
    FOLD: tl.constexpr = False,
    SPLIT: tl.constexpr = 1,
    RR: tl.constexpr = 16,
    MX: tl.constexpr = False,
    QIN: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    PDL_PF: tl.constexpr = False,
):
    """splitk._lin_fp8_splitk_kernel with block-diagonal grouping: tile pid_n's rows belong to group
    g = pid_n * BN // R, whose A operand is x[:, g*K : (g+1)*K] (x row stride XS).
    QIN (MX only): x is quant_act(o)'s E4M3 codes [M, G*K] and qs_ptr its UE8M0 bytes [M, G*K/32]."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    if USE_PDL:
        if PDL_PF:  # weights only before the wait
            _pf_weights(
                w_ptr,
                ws_ptr,
                pid_n * BN,
                K,
                WSK,
                pid_k * k_per_split,
                tl.minimum(pid_k * k_per_split + k_per_split, K),
                BN,
                BK,
            )
        tl.extra.cuda.gdc_wait()  # every CTA, before any activation read or any write
        tl.extra.cuda.gdc_launch_dependents()  # the engine's early trigger, right after the wait
    n0 = pid_n * BN
    g = n0 // R
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    KB: tl.constexpr = BK // 32
    rb = tl.arange(0, KB)
    rc = tl.arange(0, 32)
    rk = tl.arange(0, BK)
    nb0 = pid_n * (BN // 32)
    acc0 = tl.zeros((BM, 32), dtype=tl.float32)
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)
    acc2 = tl.zeros((BM, 32), dtype=tl.float32)
    acc3 = tl.zeros((BM, 32), dtype=tl.float32)
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    xrow = x_ptr + rm[:, None, None].to(tl.int64) * XS + g * K
    if MX:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        xrow2 = x_ptr + rm[:, None].to(tl.int64) * XS + g * K
        rnw = n0 + tl.arange(0, BN)
        for k0 in range(k_lo, k_hi, BK):
            if QIN:
                q8 = tl.load(xrow2 + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
                e = tl.load(
                    qs_ptr + rm[:, None] * (XS // 32) + g * (K // 32) + (k0 // 32 + rb)[None, :],
                    mask=mmask[:, None],
                    other=127,
                )
            else:
                x = tl.load(xrow2 + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(
                    tl.float32
                )
                q8, e = _mx_quant_tile(x)
            wt, sw = _mx_w_tile(w_ptr, ws_ptr, rnw, k0, K, WSK, BK)
            acc = _mx_kstep(acc, q8, e, wt, sw)
        if BN == 32:
            acc0 = acc
        elif BN == 64:
            acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, [BM, 2, 32]), [0, 2, 1]))
        else:
            a4 = tl.reshape(tl.permute(tl.reshape(acc, [BM, 4, 32]), [0, 2, 1]), [BM, 32, 2, 2])
            ev, od = tl.split(a4)  # j = 2a + b: b = 0 / 1
            acc0, acc2 = tl.split(ev)
            acc1, acc3 = tl.split(od)
    else:
        for k0 in range(k_lo, k_hi, BK):
            kx = k0 + rb[None, :, None] * 32 + rc[None, None, :]  # [1, KB, 32]
            x = tl.load(xrow + kx, mask=mmask[:, None, None], other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-4)  # [BM, KB]
            e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
            s = (e << 23).to(tl.float32, bitcast=True)
            inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 1/s, exact
            q = x * inv[:, :, None]
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            q8 = q.to(tl.float8e4nv)
            kb = k0 // 32 + rb
            xq = q8.to(tl.float32) * s[:, :, None]  # exact
            a, b = _wsub(xq, ws_ptr, w_ptr, nb0, kb, rk, k0, K, WSK, BM, BK)
            acc0 = tl.dot(a, b, acc0)
            if BN >= 64:
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 1, kb, rk, k0, K, WSK, BM, BK)
                acc1 = tl.dot(a, b, acc1)
            if BN >= 128:
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 2, kb, rk, k0, K, WSK, BM, BK)
                acc2 = tl.dot(a, b, acc2)
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 3, kb, rk, k0, K, WSK, BM, BK)
                acc3 = tl.dot(a, b, acc3)
    om = mmask[:, None]
    rn = n0 + tl.arange(0, 32)
    if ONE:
        optr = o_ptr + rm[:, None] * N + rn[None, :]
        tl.store(optr, acc0.to(tl.bfloat16), mask=om)
        if BN >= 64:
            tl.store(optr + 32, acc1.to(tl.bfloat16), mask=om)
        if BN >= 128:
            tl.store(optr + 64, acc2.to(tl.bfloat16), mask=om)
            tl.store(optr + 96, acc3.to(tl.bfloat16), mask=om)
    else:
        pptr = p_ptr + (pid_k * M + rm[:, None]).to(tl.int64) * N + rn[None, :]
        tl.store(pptr, acc0, mask=om)
        if BN >= 64:
            tl.store(pptr + 32, acc1, mask=om)
        if BN >= 128:
            tl.store(pptr + 64, acc2, mask=om)
            tl.store(pptr + 96, acc3, mask=om)
        if FOLD:
            # splitk's folded reduce, unchanged
            tl.debug_barrier()
            tile = pid_m * tl.num_programs(0) + pid_n
            old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if old == SPLIT - 1:
                MN = M * N
                r_hi = tl.minimum(M - pid_m * BM, BM)
                for r0 in range(0, r_hi, RR):
                    rr = pid_m * BM + r0 + tl.arange(0, RR)
                    mk = (rr < M)[:, None]
                    pb = p_ptr + rr[:, None].to(tl.int64) * N + rn[None, :]
                    ob = o_ptr + rr[:, None] * N + rn[None, :]
                    for j in tl.static_range(BN // 32):
                        r = tl.load(pb + j * 32, mask=mk, other=0.0, cache_modifier=".cg")
                        for i in tl.static_range(1, SPLIT):
                            r += tl.load(
                                pb + i * MN + j * 32, mask=mk, other=0.0, cache_modifier=".cg"
                            )
                        tl.store(ob + j * 32, r.to(tl.bfloat16), mask=mk)
                tl.store(c_ptr + tile, 0)


# (N, K, BM) -> (BN, BK, SPLIT, warps, stages, MX): one TP4 rank's wo_a (G_local = 2, R = 1024, Din = 4096), from
# the engine's graph-replay sweep with L2 flushed (MX mainloop): T = 1/8/16 8.37/8.66/9.05 us, T = 32 9.64 us.
# SPLIT stays 8 (SPLIT 4 doubles the FP32 chain and the error against an FP64 reference).
TUNED: dict[tuple, tuple] = {
    (2048, 4096, 16): (32, 64, 8, 4, 4, 1),  # T <= 16: 512 CTAs, folded reduce (one launch)
    (2048, 4096, 32): (64, 64, 8, 4, 3, 1),  # 16 < T <= 32: GEMM + reduce
}
# ---- mid T (MAX_M < T < MID_MAX_T): o quantized once by quant_act, the GEMM reads the codes (QIN) through
# mx_kstep's k-loop, partials summed in index order by the reduce launch (the in-launch fold was slower at every
# BM 64/128 config). Engine us/call vs a quantize -> dequant + cuBLAS bmm chain: T=33 11.05 vs 22.5 | 64 11.86 vs
# 24.2 | 128 13.47 vs 27.1. Against an FP64 reference: SPLIT 8 at T <= 64, 4 at T <= 128, 2 at T <= 512.
# (n, k) -> [(T_max, (BM, BN, BK, SPLIT, warps, stages))]
MID_TUNED: dict[tuple, list] = {
    (2048, 4096): [
        (64, (64, 32, 128, 8, 4, 3)),
        (128, (64, 64, 128, 4, 4, 3)),
        (512, (64, 64, 128, 2, 4, 3)),
        (MID_MAX_T - 1, (64, 64, 128, 1, 4, 3)),
    ],
}
_CFG: dict[tuple, tuple] = {}


def supported(t: int, n: int, din: int, groups: int) -> bool:
    """The grouped layout and a tiling for T rows: an untuned (N, Din) takes splitk's default tile at T <= 32 only."""
    r = n // groups
    if not (n % groups == 0 and r % 32 == 0 and din % 128 == 0 and 0 < t < MID_MAX_T):
        return False
    return t <= MAX_M or ((n, din) in MID_TUNED and r % 128 == 0)


def pick(m: int, n: int, k: int, r: int, dev) -> tuple:
    """(BM, BN, BK, SPLIT, k_per_split, warps, stages, grid, red_grid, qin); tiles never straddle groups."""
    if m > MAX_M:
        bm, bn, bk, split, warps, stages = next(c for t_max, c in MID_TUNED[(n, k)] if m <= t_max)
        mx, qin = 1, True
    else:
        bm = _sk.bm_of(m)
        cfg = TUNED.get((n, k, bm))
        qin = False
        if cfg is None:
            bn = 32
            bk = 128 if (bm <= 16 and k % 128 == 0) else 64
            warps, stages, mx = 4, 3, 0
            tiles = (n // bn) * triton.cdiv(m, bm)
            split = min(16, triton.cdiv(2 * _sk._num_sms(dev), tiles))
        else:
            bn, bk, split, warps, stages, mx = cfg
    assert n % bn == 0 and r % bn == 0 and k % bk == 0, (n, r, k, bn, bk)
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)
    grid = (n // bn, split, triton.cdiv(m, bm))
    red = (triton.cdiv(m * n, _sk._RED_BLOCK),)
    return bm, bn, bk, split, kps, warps, stages, grid, red, mx, qin


def wo_a_splitk(o: torch.Tensor, w: torch.Tensor, s: torch.Tensor, groups: int) -> torch.Tensor:
    """o [T, G, Din] BF16 contiguous (0 < T < MID_MAX_T), w [G*R, Din] E4M3, s [G*R/32, Din/32] raw UE8M0 ->
    [T, G*R] BF16 contiguous."""
    t, g, din = o.shape
    n = w.shape[0]
    r = n // groups
    key = (t, n, din, r)
    c = _CFG.get(key)
    if c is None:
        c = _CFG[key] = pick(t, n, din, r, o.device)
    bm, bn, bk, split, kps, warps, stages, grid, red, mx, qin = c
    out = torch.empty((t, n), device=o.device, dtype=torch.bfloat16)
    part = torch.empty((split, t, n), device=o.device, dtype=torch.float32) if split > 1 else out
    x, qs = o, out
    if qin:
        x, qs = quant_act(o.view(t, g * din))  # [T, G*Din] E4M3, [T, G*Din/32] uint8
    cnt = None
    if split > 1 and t <= MAX_M and bm <= _sk.FOLD_MAX_BM and grid[0] * grid[2] <= _counters._TILES:
        cnt = _counters.counters(o.device)
    folded = cnt is not None
    _wo_a_splitk_kernel[grid](
        x,
        w,
        s,
        part,
        out,
        qs,
        cnt if folded else out,
        t,
        n,
        din,
        g * din,
        r,
        s.shape[1],
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=split == 1,
        FOLD=folded,
        SPLIT=split if folded else 1,
        RR=min(_sk.FOLD_RR, bm) if folded else 16,
        MX=bool(mx),
        QIN=qin,
        **(_sk._PDL_KW if t <= MAX_M else {}),
        num_warps=warps,
        num_stages=stages,
    )
    if split > 1 and not folded:
        _splitk_reduce_kernel[red](
            part,
            out,
            t * n,
            SPLIT=split,
            BLOCK=_sk._RED_BLOCK,
            PDL_TRIGGER=t <= MAX_M,
            num_warps=4,
        )
    return out
