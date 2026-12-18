# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported from the old sm_120 stack's ops/mhc/lagged_split.py (its K1 kernel); dropped: the K2 / side-stream wiring,
# the router K1 fold, the env PDL read and the warm-up helper.
"""K1 of a 1..8-row lagged boundary: post update + lagged collapse + RMSNorm, one Triton program per row.

    new_r[j]    = bf16(fma_k(comb[k][j], r_prev[k], post[j] * x))      (post update)
    li          = bf16(fma_j(pre[j], new_r[j], 0))                      (lagged collapse)
    layer_input = bf16((li * rsqrt(sum(li^2) / hidden + eps)) * w)      (RMSNorm)

K1 reproduces `mhcBigFuseKernel`'s Phase 2 arithmetic (the mhc kernels are built with --use_fast_math) for a block of
`REDUCER_THREADS + 32` threads: thread `t` sums the 8-element chunks `t, t + P, ...` sequentially, each pair as
`fma(x, x, y * y)`; then lane 0 of a warp xor-butterfly (16, 8, 4, 2, 1), a sequential sum over warps from 0, and
`rsqrt.approx(fma(total, rcp.approx(hidden), eps))`. With a BigFuse block of 512 (the small-M tactics' width) the
result is therefore bitwise the fused boundary's layer input. Every order-sensitive step is written as explicit
elementwise FP32 ops (no `tl.sum`, whose association Triton may change with the layout).

Trigger first (with PDL, from `TRIGGER_FIRST_MIN_ROWS` rows): the kernel launches its PDL dependents before its own
wait, so the successor stages its constant weights while the all-reduce before K1 still runs; K1 loads only the
constant norm weight before its wait.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

REDUCER_THREADS = 480  # Phase-2 thread count K1 mirrors: mhcBigFuseKernel at block size 512
TRIGGER_FIRST_MIN_ROWS = (
    4  # below it the dependent's early launch costs more than its staging hides
)
_NUM_WARPS = 4


@triton.jit
def _k1_chunk(
    i: tl.constexpr,
    t,
    v4,
    h2,
    xbase,
    rbase,
    post_ptr,
    comb_ptr,
    pre_ptr,
    tok,
    P: tl.constexpr,
    NCHUNK: tl.constexpr,
    HIDDEN: tl.constexpr,
    P_PAD: tl.constexpr,
):
    """Chunk i of every thread t (elements 8 * (i * P + t) + [0, 8)): bf16 li [P_PAD, 4, 2]."""
    chunk = i * P + t
    cm = (t < P) & (chunk < NCHUNK)
    offs = chunk[:, None, None] * 8 + v4[None, :, None] * 2 + h2[None, None, :]
    m3 = cm[:, None, None] & (v4[None, :, None] < 4) & (h2[None, None, :] < 2)
    x = tl.load(xbase + offs, mask=m3, other=0.0).to(tl.float32)
    r0 = tl.load(rbase + offs, mask=m3, other=0.0).to(tl.float32)
    r1 = tl.load(rbase + HIDDEN + offs, mask=m3, other=0.0).to(tl.float32)
    r2 = tl.load(rbase + 2 * HIDDEN + offs, mask=m3, other=0.0).to(tl.float32)
    r3 = tl.load(rbase + 3 * HIDDEN + offs, mask=m3, other=0.0).to(tl.float32)
    li = tl.zeros([P_PAD, 4, 2], dtype=tl.float32)
    for j in tl.static_range(4):
        # new_r[j] = post[j] * x, then fma(comb[k][j], r[k], .) for k = 0..3 (post-update order).
        nr = tl.load(post_ptr + tok * 4 + j) * x
        nr = tl.fma(tl.load(comb_ptr + tok * 16 + 0 * 4 + j), r0, nr)
        nr = tl.fma(tl.load(comb_ptr + tok * 16 + 1 * 4 + j), r1, nr)
        nr = tl.fma(tl.load(comb_ptr + tok * 16 + 2 * 4 + j), r2, nr)
        nr = tl.fma(tl.load(comb_ptr + tok * 16 + 3 * 4 + j), r3, nr)
        nr = nr.to(tl.bfloat16).to(tl.float32)
        # Lagged collapse: fma from 0 over j = 0..3 with the previous sublayer's pre.
        li = tl.fma(tl.load(pre_ptr + tok * 4 + j), nr, li)
    return li.to(tl.bfloat16), offs, m3


@triton.jit
def _k1_sumsq(li_b, s, P_PAD: tl.constexpr):
    """s += fma(x, x, y * y) for pairs v = 0, 1, 2, 3 of the chunk, in that order."""
    lx, ly = tl.split(li_b.to(tl.float32))
    term = tl.fma(lx, lx, ly * ly)
    t_even, t_odd = tl.split(tl.reshape(term, [P_PAD, 2, 2]))
    tv0, tv2 = tl.split(t_even)
    tv1, tv3 = tl.split(t_odd)
    s = s + tv0
    s = s + tv1
    s = s + tv2
    s = s + tv3
    return s


@triton.jit
def _k1_norm(li_b, nw_b, rstd3):
    return ((li_b.to(tl.float32) * rstd3) * nw_b.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _halves(v, R: tl.constexpr, H: tl.constexpr):
    """v [R, 2H] -> (v[:, :H], v[:, H:]) by data movement only."""
    return tl.split(tl.permute(tl.reshape(v, [R, 2, H]), (0, 2, 1)))


@triton.jit
def _evod(v, N: tl.constexpr):
    """v [N] -> (v[0::2], v[1::2]) by data movement only."""
    return tl.split(tl.reshape(v, [N // 2, 2]))


@triton.jit
def _lane0_butterfly(s, W_PAD: tl.constexpr):
    """[P_PAD] partials -> [W_PAD] lane-0 values of `s += shfl_xor(s, off)`, off = 16, 8, 4, 2, 1."""
    s2 = tl.reshape(s, [W_PAD, 32])  # [w, k] = lane k of warp w
    lo, hi = _halves(s2, W_PAD, 16)
    a = lo + hi
    lo, hi = _halves(a, W_PAD, 8)
    b = lo + hi
    lo, hi = _halves(b, W_PAD, 4)
    c = lo + hi
    lo, hi = _halves(c, W_PAD, 2)
    d = lo + hi
    d0, d1 = tl.split(d)
    return d0 + d1


@triton.jit
def _seq_add(t, wk, k: tl.constexpr, W: tl.constexpr):
    if k < W:
        t = t + wk
    return t


@triton.jit
def _warp_sum(wv, W: tl.constexpr, W_PAD: tl.constexpr):
    """total = w_0 + w_1 + ... + w_{W-1}, sequential scalar adds (shape [1])."""
    if W_PAD == 4:
        e, o = _evod(wv, 4)
        w0, w2 = _evod(e, 2)
        w1, w3 = _evod(o, 2)
        t = w0
        t = _seq_add(t, w1, 1, W)
        t = _seq_add(t, w2, 2, W)
        t = _seq_add(t, w3, 3, W)
    elif W_PAD == 8:
        e, o = _evod(wv, 8)
        ee, eo = _evod(e, 4)
        oe, oo = _evod(o, 4)
        w0, w4 = _evod(ee, 2)
        w2, w6 = _evod(eo, 2)
        w1, w5 = _evod(oe, 2)
        w3, w7 = _evod(oo, 2)
        t = w0
        t = _seq_add(t, w1, 1, W)
        t = _seq_add(t, w2, 2, W)
        t = _seq_add(t, w3, 3, W)
        t = _seq_add(t, w4, 4, W)
        t = _seq_add(t, w5, 5, W)
        t = _seq_add(t, w6, 6, W)
        t = _seq_add(t, w7, 7, W)
    else:
        tl.static_assert(W_PAD == 16)
        e, o = _evod(wv, 16)
        ee, eo = _evod(e, 8)
        oe, oo = _evod(o, 8)
        eee, eeo = _evod(ee, 4)
        eoe, eoo = _evod(eo, 4)
        oee, oeo = _evod(oe, 4)
        ooe, ooo = _evod(oo, 4)
        w0, w8 = _evod(eee, 2)
        w4, w12 = _evod(eeo, 2)
        w2, w10 = _evod(eoe, 2)
        w6, w14 = _evod(eoo, 2)
        w1, w9 = _evod(oee, 2)
        w5, w13 = _evod(oeo, 2)
        w3, w11 = _evod(ooe, 2)
        w7, w15 = _evod(ooo, 2)
        t = w0
        t = _seq_add(t, w1, 1, W)
        t = _seq_add(t, w2, 2, W)
        t = _seq_add(t, w3, 3, W)
        t = _seq_add(t, w4, 4, W)
        t = _seq_add(t, w5, 5, W)
        t = _seq_add(t, w6, 6, W)
        t = _seq_add(t, w7, 7, W)
        t = _seq_add(t, w8, 8, W)
        t = _seq_add(t, w9, 9, W)
        t = _seq_add(t, w10, 10, W)
        t = _seq_add(t, w11, 11, W)
        t = _seq_add(t, w12, 12, W)
        t = _seq_add(t, w13, 13, W)
        t = _seq_add(t, w14, 14, W)
        t = _seq_add(t, w15, 15, W)
    return t


@triton.jit
def _nw_offs(i: tl.constexpr, t, v4, h2, P: tl.constexpr, NCHUNK: tl.constexpr):
    chunk = i * P + t
    cm = (t < P) & (chunk < NCHUNK)
    offs = chunk[:, None, None] * 8 + v4[None, :, None] * 2 + h2[None, None, :]
    m3 = cm[:, None, None] & (v4[None, :, None] < 4) & (h2[None, None, :] < 2)
    return offs, m3


@triton.jit
def _mhc_lagged_layer_input_kernel(
    x_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    nw_ptr,
    out_ptr,
    norm_eps,
    HIDDEN: tl.constexpr,
    P: tl.constexpr,
    P_PAD: tl.constexpr,
    NI: tl.constexpr,
    W: tl.constexpr,
    W_PAD: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    TRIGGER_FIRST: tl.constexpr,
):
    NCHUNK: tl.constexpr = HIDDEN // 8
    t = tl.arange(0, P_PAD)
    v4 = tl.arange(0, 4)
    h2 = tl.arange(0, 2)
    if LAUNCH_WITH_PDL:
        if TRIGGER_FIRST:
            tl.extra.cuda.gdc_launch_dependents()
    # The norm weight is a constant module weight that no preceding kernel writes: it is the only
    # load issued before the PDL wait.
    n0o, n0m = _nw_offs(0, t, v4, h2, P, NCHUNK)
    nw0 = tl.load(nw_ptr + n0o, mask=n0m, other=0.0)
    if NI > 1:
        n1o, n1m = _nw_offs(1, t, v4, h2, P, NCHUNK)
        nw1 = tl.load(nw_ptr + n1o, mask=n1m, other=0.0)
    if NI > 2:
        n2o, n2m = _nw_offs(2, t, v4, h2, P, NCHUNK)
        nw2 = tl.load(nw_ptr + n2o, mask=n2m, other=0.0)
    if LAUNCH_WITH_PDL:
        # Every input other than the norm weight is read after the wait (memory clobber).
        gdc_wait_with_memory_clobber()
        if not TRIGGER_FIRST:
            tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0).to(tl.int64)

    obase = out_ptr + tok * HIDDEN
    xbase = x_ptr + tok * HIDDEN
    rbase = res_ptr + tok * (4 * HIDDEN)
    s = tl.zeros([P_PAD], dtype=tl.float32)
    li0, o0, m0 = _k1_chunk(
        0, t, v4, h2, xbase, rbase, post_ptr, comb_ptr, pre_ptr, tok, P, NCHUNK, HIDDEN, P_PAD
    )
    s = _k1_sumsq(li0, s, P_PAD)
    if NI > 1:
        li1, o1, m1 = _k1_chunk(
            1, t, v4, h2, xbase, rbase, post_ptr, comb_ptr, pre_ptr, tok, P, NCHUNK, HIDDEN, P_PAD
        )
        s = _k1_sumsq(li1, s, P_PAD)
    if NI > 2:
        li2, o2, m2 = _k1_chunk(
            2, t, v4, h2, xbase, rbase, post_ptr, comb_ptr, pre_ptr, tok, P, NCHUNK, HIDDEN, P_PAD
        )
        s = _k1_sumsq(li2, s, P_PAD)
    if NI > 3:
        # Further chunks (small P) are staged in `out` and reloaded below.
        for i in tl.static_range(3, NI):
            lik, ok, mk = _k1_chunk(
                i,
                t,
                v4,
                h2,
                xbase,
                rbase,
                post_ptr,
                comb_ptr,
                pre_ptr,
                tok,
                P,
                NCHUNK,
                HIDDEN,
                P_PAD,
            )
            s = _k1_sumsq(lik, s, P_PAD)
            tl.store(obase + ok, lik, mask=mk)

    total = _warp_sum(_lane0_butterfly(s, W_PAD), W, W_PAD)
    # mhcKernels (--use_fast_math): FFMA.FTZ total * MUFU.RCP(hidden) + eps, then MUFU.RSQ.
    hidden_f = tl.full([1], HIDDEN, tl.float32)
    rcp = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [hidden_f], dtype=tl.float32, is_pure=True, pack=1
    )
    total1 = tl.full([1], 0.0, tl.float32) + total
    arg = tl.fma(total1, rcp, tl.full([1], 0.0, tl.float32) + norm_eps)
    rstd3 = tl.reshape(tl.math.rsqrt(arg), [1, 1, 1])

    tl.store(obase + o0, _k1_norm(li0, nw0, rstd3), mask=m0)
    if NI > 1:
        tl.store(obase + o1, _k1_norm(li1, nw1, rstd3), mask=m1)
    if NI > 2:
        tl.store(obase + o2, _k1_norm(li2, nw2, rstd3), mask=m2)
    if NI > 3:
        for i in tl.static_range(3, NI):
            offs, m3 = _nw_offs(i, t, v4, h2, P, NCHUNK)
            lik = tl.load(obase + offs, mask=m3, other=0.0)
            nwk = tl.load(nw_ptr + offs, mask=m3, other=0.0)
            tl.store(obase + offs, _k1_norm(lik, nwk, rstd3), mask=m3)


def lagged_layer_input(x_prev, residual, post, comb, pre, norm_weight, norm_eps: float, pdl: bool,
                       trigger_first: bool) -> torch.Tensor:  # fmt: skip
    """K1 -> layer input `[M, hidden]` BF16 (see the module docstring)."""
    m, hidden = x_prev.shape
    out = torch.empty_like(x_prev)
    nchunk = hidden // 8
    p = REDUCER_THREADS
    w = p // 32
    _mhc_lagged_layer_input_kernel[(m,)](
        x_prev, residual, post, comb, pre, norm_weight, out, float(norm_eps), HIDDEN=hidden, P=p,
        P_PAD=triton.next_power_of_2(p), NI=(nchunk + p - 1) // p, W=w, W_PAD=triton.next_power_of_2(w),
        LAUNCH_WITH_PDL=bool(pdl), TRIGGER_FIRST=bool(pdl and trigger_first and m >= TRIGGER_FIRST_MIN_ROWS),
        num_warps=_NUM_WARPS, enable_fp_fusion=False, launch_pdl=bool(pdl),
    )  # fmt: skip
    return out
