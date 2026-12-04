# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lagged mHC boundary split for decode steps of 1..``SPLIT_MAX_ROWS`` rows on SM120.

In V4.1's lagged wiring a boundary's ``layer_input`` depends only on the post-updated residual and
the PREVIOUS sublayer's ``pre``, not on the boundary's own coefficient GEMM or Sinkhorn. So the
critical path needs only

    new_r[j]    = bf16(fma_k(comb[k][j], r_prev[k], post[j] * x))      (post update)
    li          = bf16(fma_j(pre_ext[j], new_r[j], 0))                  (lagged collapse)
    layer_input = bf16((li * rsqrt(sum(li^2) / hidden + eps)) * w)      (RMSNorm)

which K1 (:func:`mhc_lagged_layer_input`, one Triton program per row) computes on the main stream.
K2, the boundary's full ``mHC.fused_hc_lagged`` (post update + coefficient GEMM + Sinkhorn, the
shared module's own implementation, deterministic for replicated streams), runs on the coefficient
stream; its residual / pre / post / comb are the boundary's other outputs and its own layer_input
is discarded. The sublayer joins K2 before it reads them.

K1 reproduces ``mhcBigFuseKernel``'s Phase 2 arithmetic (mhcKernels are built with --use_fast_math)
for a block of ``K1_REDUCER_THREADS + 32`` threads: thread ``t`` sums the 8-element chunks
``t, t + P, ...`` sequentially, each pair as ``fma(x, x, y * y)``; then lane 0 of a warp
xor-butterfly (16, 8, 4, 2, 1), a sequential sum over warps from 0, and
``rsqrt.approx(fma(total, rcp.approx(hidden), eps))``. With a BigFuse block size of 512 (the
small-M tactics' width) K1's layer_input is therefore bitwise K2's; with another width it differs
from it only in the order of the RMSNorm's sum of squares. Every order-sensitive step is written as
explicit elementwise FP32 ops (no tl.sum, whose association Triton may change with the layout).

K1 fold (1..``K1_FOLD_MAX_ROWS`` rows, the FFN boundary): K1 is not launched; the MoE's fused router
launch (``native_ops.dsv4_fused_router[_route]_k1fold``) computes layer_input after its PDL wait,
with the same ``K1_REDUCER_THREADS`` and bitwise the same result (:class:`K1FoldPending`).

Trigger first (the attention boundary, from ``K1_TRIGGER_FIRST_MIN_ROWS`` rows): K1 launches its
PDL dependents before its own wait, so the attention's input projection stages its constant
weights while the all-reduce before K1 still polls its peers. K1 loads only the constant norm
weight before its wait.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

# Rows up to which a boundary splits into K1 (main stream) and K2 (coefficient stream).
SPLIT_MAX_ROWS = 8
# Phase-2 thread count K1 mirrors: mhcBigFuseKernel at block size 512.
K1_REDUCER_THREADS = 480
# Trigger first pays only from this row count up: below it the dependent's early launch costs more
# than its staging hides inside a ~3 us all-reduce.
K1_TRIGGER_FIRST_MIN_ROWS = 4
# K1 fold at the FFN boundary: the fold saves ~4 / ~3 us per layer at 1 / 2 rows and costs ~3 us
# per layer at 4 (every router CTA reads M x 50 KB of K1 inputs).
K1_FOLD_MAX_ROWS = 2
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
                i, t, v4, h2, xbase, rbase, post_ptr, comb_ptr, pre_ptr, tok, P, NCHUNK, HIDDEN, P_PAD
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


def mhc_lagged_layer_input(
    x_prev: torch.Tensor,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix_ext: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    reducer_threads: int = K1_REDUCER_THREADS,
    trigger_first: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> torch.Tensor:
    """K1: post update + lagged collapse + RMSNorm -> layer_input [M, hidden] BF16.

    Bitwise the ``layer_input`` of ``mhc_fused_hc(..., pre_mix_ext=...)`` run with a BigFuse whose
    Phase-2 thread count is ``reducer_threads`` (96, 224, 256 or 480). ``trigger_first`` (honoured
    with PDL from ``K1_TRIGGER_FIRST_MIN_ROWS`` rows) launches the PDL dependents before this
    kernel's own wait; its successor must read nothing produced upstream before its own wait.
    """
    M, hidden = x_prev.shape
    assert residual_prev.shape == (M, 4, hidden) and residual_prev.is_contiguous()
    assert x_prev.is_contiguous() and x_prev.dtype == torch.bfloat16
    assert residual_prev.dtype == torch.bfloat16
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    assert hidden % 8 == 0
    for t in (post_mix_prev, comb_mix_prev, pre_mix_ext):
        assert t.dtype == torch.float32 and t.is_contiguous()
    P = int(reducer_threads)
    assert P in (96, 224, 256, 480), P
    if enable_pdl is None:
        enable_pdl = get_env_enable_pdl()
    if out is None:
        out = torch.empty_like(x_prev)
    if M == 0:
        return out
    nchunk = hidden // 8
    W = P // 32
    _mhc_lagged_layer_input_kernel[(M,)](
        x_prev,
        residual_prev,
        post_mix_prev,
        comb_mix_prev,
        pre_mix_ext,
        norm_weight,
        out,
        float(norm_eps),
        HIDDEN=hidden,
        P=P,
        P_PAD=triton.next_power_of_2(P),
        NI=(nchunk + P - 1) // P,
        W=W,
        W_PAD=triton.next_power_of_2(W),
        LAUNCH_WITH_PDL=bool(enable_pdl),
        TRIGGER_FIRST=bool(enable_pdl and trigger_first and M >= K1_TRIGGER_FIRST_MIN_ROWS),
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
        launch_pdl=bool(enable_pdl),
    )
    return out


class K1FoldPending:
    """The K1 of one split boundary, not launched yet: ``out`` (the boundary's layer_input) is
    written by the consumer's fused router launch (:meth:`fold_args`), or by :meth:`materialize`
    (K1 into ``out`` on the current stream) when the consumer cannot fold it; :meth:`run_copy`
    computes the same bits into its own buffer for a reader on another stream."""

    __slots__ = ("out", "args", "norm_eps", "done")

    def __init__(self, out, args, norm_eps):
        self.out = out
        self.args = args  # (x_prev, residual_prev, post, comb, pre, norm_weight)
        self.norm_eps = float(norm_eps)
        self.done = False

    def fold_args(self) -> tuple:
        """``(x_prev, residual, post, comb, pre, norm_weight, norm_eps, reducer_threads)`` for the
        fold op; marks ``out`` as produced by that launch."""
        self.done = True
        return (*self.args, self.norm_eps, K1_REDUCER_THREADS)

    def materialize(self) -> torch.Tensor:
        if not self.done:
            self.done = True
            mhc_lagged_layer_input(*self.args, self.norm_eps, out=self.out)
        return self.out

    def run_copy(self) -> torch.Tensor:
        """K1 into a fresh buffer on the current stream (a consumer on another stream)."""
        return mhc_lagged_layer_input(*self.args, self.norm_eps)


class SplitJoin:
    """Pending K2 of one split boundary: :meth:`join` makes the calling stream wait for it.

    Holds every K2 input until the join: the caller rebinds them, and the caching allocator would
    otherwise hand their blocks to later main-stream allocations while K2 still reads them.
    ``k1_fold``: the boundary's K1 when it was deferred to the consumer, else None.
    """

    __slots__ = ("event", "keep", "k1_fold")

    def __init__(self, event, keep, k1_fold=None):
        self.event = event
        self.keep = keep
        self.k1_fold = k1_fold

    def join(self) -> None:
        if self.k1_fold is not None and not self.k1_fold.done:
            raise RuntimeError("K1 fold: the consumer neither folded nor materialized layer_input")
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)
        self.event = None
        self.keep = None


def split_supported(mhc, num_rows: int, hidden: int) -> bool:
    """Host-side gate: 1..SPLIT_MAX_ROWS rows of a 4-stream mHC whose hidden size K1 serves."""
    return (
        1 <= num_rows <= SPLIT_MAX_ROWS
        and mhc.mult == 4
        and hidden == mhc.hidden_size
        and hidden % 8 == 0
        and not torch.compiler.is_compiling()
    )


def split_boundary(
    mhc,
    x_prev: torch.Tensor,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    aux_stream: Optional[torch.cuda.Stream],
    events: tuple,
    defer_k1: bool = False,
    trigger_first: bool = False,
):
    """``mhc.fused_hc_lagged`` split into K1 (this stream) and K2 (``aux_stream``).

    Returns None when the split does not apply, else ``(outputs, join)``: ``outputs`` is
    ``fused_hc_lagged``'s ``(residual, pre, post, comb, layer_input)``, ``layer_input`` usable at
    once (or, with ``defer_k1``, produced through ``join.k1_fold``) and the other four valid on the
    calling stream only after ``join.join()``. Without ``aux_stream`` both run on this stream.
    """
    n, hidden = mhc.mult, mhc.hidden_size
    if (
        norm_weight is None
        or x_prev.dtype != torch.bfloat16
        or residual_prev.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        return None
    outer_shape = residual_prev.shape[:-2]
    residual_flat = residual_prev.reshape(-1, n, hidden).contiguous()
    rows = residual_flat.shape[0]
    if not split_supported(mhc, rows, hidden):
        return None
    x_flat = x_prev.reshape(rows, hidden).contiguous()
    post_flat = post_mix_prev.reshape(rows, n)
    comb_flat = comb_mix_prev.reshape(rows, n, n)
    pre_flat = pre_mix.reshape(rows, n)
    for t in (post_flat, comb_flat, pre_flat):
        if t.dtype != torch.float32 or not t.is_contiguous():
            return None
    k1_args = (x_flat, residual_flat, post_flat, comb_flat, pre_flat, norm_weight)

    k1_fold = None
    if defer_k1 and rows <= K1_FOLD_MAX_ROWS:
        k1_fold = K1FoldPending(torch.empty_like(x_flat), k1_args, norm_eps)

    def k1():
        if k1_fold is not None:
            return k1_fold.out
        return mhc_lagged_layer_input(*k1_args, norm_eps, trigger_first=trigger_first)

    def k2():
        return mhc.fused_hc_lagged(
            x_flat,
            residual_flat,
            post_flat,
            comb_flat,
            pre_flat,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )

    event = None
    if aux_stream is None:
        layer_input = k1()
        k2_out = k2()
    else:
        ev0, ev1 = events
        ev0.record()
        layer_input = k1()
        with torch.cuda.stream(aux_stream):
            ev0.wait()
            k2_out = k2()
            ev1.record()
        event = ev1
    residual_cur, pre_cur, post_cur, comb_cur, _ = k2_out
    join = SplitJoin(
        event,
        (x_prev, residual_prev, post_mix_prev, comb_mix_prev, pre_mix, k1_args, k2_out),
        k1_fold,
    )
    outputs = (
        residual_cur.view(*outer_shape, n, hidden),
        pre_cur.view(*outer_shape, n, 1),
        post_cur.view(*outer_shape, n, 1),
        comb_cur.view(*outer_shape, n, n),
        layer_input.view(*outer_shape, hidden),
    )
    if k1_fold is not None:
        # The consumer matches the deferred K1 by tensor identity: hand it the object it receives.
        k1_fold.out = outputs[4]
    return outputs, join


def warm(device, hidden: int, eps: float = 1e-6) -> None:
    """Compile K1's launch variants (plain and trigger-first) eagerly, outside any CUDA-graph capture;
    the row count is not a specialization key."""
    if torch.cuda.is_current_stream_capturing():
        return
    dev = torch.device(device)
    for rows, trigger_first in ((1, False), (K1_TRIGGER_FIRST_MIN_ROWS, True)):
        mhc_lagged_layer_input(
            torch.zeros(rows, hidden, dtype=torch.bfloat16, device=dev),
            torch.zeros(rows, 4, hidden, dtype=torch.bfloat16, device=dev),
            torch.zeros(rows, 4, dtype=torch.float32, device=dev),
            torch.zeros(rows, 4, 4, dtype=torch.float32, device=dev),
            torch.zeros(rows, 4, dtype=torch.float32, device=dev),
            torch.ones(hidden, dtype=torch.bfloat16, device=dev),
            eps,
            trigger_first=trigger_first,
        )
