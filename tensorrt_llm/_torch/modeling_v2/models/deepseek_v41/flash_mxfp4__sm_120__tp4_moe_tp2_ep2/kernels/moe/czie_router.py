# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 router at 9..128 rows (sqrt-softplus scores, noaux_tc bias, top-6, normalized x
routed_scaling_factor) as a promoted-FP32 BF16 split-K GEMM plus one epilogue launch that also builds the routing
pack of the persistent routed-expert kernel (czie_persist.py).

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/ffn.py (_gate_gemm_kernel, GATE_GEMM_CONFIGS)
and kernels/gate_route.py (_gate_route_kernel without FOLD_GEMM, as served), the engine's served decode path: the
routing folded into the router's epilogue (3 launches -> 2; engine stage 0, jobs 4366 / 4376: 10.41 / 10.48 / 11.98
/ 14.25 -> 7.27 / 7.60 / 9.33 / 13.28 us per layer at T = 8 / 16 / 32 / 128). Kernel bodies are the engine's; this
copy drops the paths this target never runs (the unfolded _gate_splitk / route_decode_q launches, the GEMM's
wave-tail split above 1536 rows, CUDA-graph padding tags).

  * _gate_gemm: x [T, D] BF16 @ w [E, D]^T BF16 on tensor cores; each BK-wide tl.dot starts from zero and is added
    to the running FP32 sum with a separate IEEE add (add.rn.f32), split-K partials [S, T, E] FP32. Launched
    WITHOUT the programmatic attribute (it orders the chain behind every earlier kernel of the stream, which the
    persistent kernel's self-resetting control words rely on), early trigger for the epilogue.
  * _gate_route: programs [0, NQ) quantize x (1x32 UE8M0 / E4M3, the routed experts' activation); programs
    [NQ, NQ + T) one token each: scores = sum_s partial[s] in index order (add.rn), softplus (threshold 20,
    libdevice log1p / exp), sqrt_rn, + bias -> top-k by one packed int64 max per pick (lowest index wins exact ties,
    -0.0 ties +0.0), the picked unbiased scores re-derived from their own partials, normalized by the exact
    torch.sum tree of K <= 8 values, div_rn by (sum + 1e-20), * route_scale; then a release bump of a
    self-resetting counter, and the LAST arriver builds the routing pack (histogram of the local pairs, the w13 / w2
    tile tables, the stable sort of the local pairs by expert). PDL: waits first in every program, triggers the
    persistent launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice

from .czie_helpers import _INV_FP8_MAX, _add_rn, _pick, _pow2_ceil_exp
from .czie_persist import RouteDecode, decode_plan, route_shapes, routeq_qb


@triton.jit
def _gate_gemm_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # x [M, K] and w [N, K] row-major (contiguous). No programmatic attribute: it orders the chain behind every
    # earlier kernel of the stream. Early trigger for the epilogue launch (it waits for this whole grid).
    tl.extra.cuda.gdc_launch_dependents()
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = ps.to(tl.int64) * K_SPLIT
    ap = x_ptr + rm[:, None].to(tl.int64) * K + k0 + rk[None, :]
    bp = w_ptr + rn[None, :].to(tl.int64) * K + k0 + rk[:, None]
    am, bm = rm[:, None] < M, rn[None, :] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_SPLIT, BK):
        a = tl.load(ap, mask=am, other=0.0)
        b = tl.load(bp, mask=bm, other=0.0)
        acc = _add_rn(acc, tl.dot(a, b))
        ap += BK
        bp += BK
    out = p_ptr + (ps.to(tl.int64) * M + rm[:, None]) * N + rn[None, :]
    tl.store(out, acc, mask=am & bm)


@triton.jit
def _topk_token(
    p_ptr,
    b_ptr,
    wo_ptr,
    io_ptr,
    route_scale,
    t,
    T,
    N,
    SPLIT: tl.constexpr,
    KTOP: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """One token's epilogue on scores = sum_s partial[s] (index order): the engine's _gate_splitk_kernel body, with
    .cg loads (the partials were written by another grid)."""
    e = tl.arange(0, BLOCK_E)
    m = e < N
    x = tl.load(p_ptr + t * N + e, mask=m, other=0.0, cache_modifier=".cg")
    for s in tl.static_range(1, SPLIT):
        x = _add_rn(
            x, tl.load(p_ptr + (s * T + t) * N + e, mask=m, other=0.0, cache_modifier=".cg")
        )
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))  # F.softplus, threshold 20
    sc = tl.sqrt_rn(sp)
    bias = tl.load(b_ptr + e, mask=m, other=0.0).to(tl.float32)
    biased = tl.where(m, sc + bias, float("-inf"))
    kk = tl.arange(0, KP)
    # one packed int64 max per pick: high word = order-preserving int32 of biased (-0.0 folded onto +0.0, so
    # it ties +0.0 as ==), low word = BLOCK_E - 1 - e (the lowest index wins exact ties)
    fb = biased.to(tl.int32, bitcast=True)
    fb = tl.where(fb == -2147483648, 0, fb)
    fk = tl.where(fb < 0, fb ^ 0x7FFFFFFF, fb)
    key = (fk.to(tl.int64) << 32) | (BLOCK_E - 1 - e).to(tl.int64)
    iv = tl.zeros([KP], dtype=tl.int32)
    for j in tl.static_range(KTOP):
        kmax = tl.max(key, axis=0)
        idx = BLOCK_E - 1 - kmax.to(tl.int32)
        iv = tl.where(kk == j, idx, iv)
        key = tl.where(e == idx, -9223372036854775807, key)  # below every live key (-inf included)
    # the K picked scores re-derived on a [KP] vector from their own partials with sc's op chain (bitwise sc[idx])
    kq = kk < KTOP
    xv = tl.load(p_ptr + t * N + iv, mask=kq, other=0.0, cache_modifier=".cg")
    for s in tl.static_range(1, SPLIT):
        xv = _add_rn(
            xv, tl.load(p_ptr + (s * T + t) * N + iv, mask=kq, other=0.0, cache_modifier=".cg")
        )
    spv = tl.where(xv > 20.0, xv, libdevice.log1p(libdevice.exp(xv)))
    wv = tl.where(kq, tl.sqrt_rn(spv), 0.0)
    # torch's sum(dim=-1) over the K (<= 8) weights, bitwise (every summation tree enumerated against torch)
    lane0 = (_pick(wv, kk, 0) + _pick(wv, kk, 4)) + (_pick(wv, kk, 2) + _pick(wv, kk, 6))
    lane1 = (_pick(wv, kk, 1) + _pick(wv, kk, 5)) + (_pick(wv, kk, 3) + _pick(wv, kk, 7))
    tot = lane0 + lane1
    wn = tl.div_rn(wv, tot + 1e-20) * route_scale
    tl.store(wo_ptr + t * KTOP + kk, wn, mask=kq)
    tl.store(io_ptr + t * KTOP + kk, iv.to(tl.int64), mask=kq)


@triton.jit
def _route_tiles(t_ptr, maxt, cnt, start, jj, BMT: tl.constexpr, TB: tl.constexpr):
    """One tile table, written per expert: tile texcl[j] + k of expert j is
    (j, start_j + k * BMT, min(start_j + (k + 1) * BMT, start_j + cnt_j)); (0, 0, 0) from the last tile to maxt."""
    nt = (cnt + BMT - 1) // BMT
    tincl = tl.cumsum(nt, axis=0)
    texcl = tincl - nt
    total = tl.sum(nt, axis=0)
    kmx = tl.max(nt, axis=0)
    for k in range(0, kmx):
        ti = texcl + k
        ok = (k < nt) & (ti < maxt)
        r0 = start + k * BMT
        r1 = tl.minimum(r0 + BMT, start + cnt)
        tl.store(t_ptr + 3 * ti, jj, mask=ok)
        tl.store(t_ptr + 3 * ti + 1, r0, mask=ok)
        tl.store(t_ptr + 3 * ti + 2, r1, mask=ok)
    for c0 in range(0, maxt, TB):
        i = c0 + tl.arange(0, TB)
        zm = (i >= total) & (i < maxt)
        z = tl.zeros([TB], dtype=tl.int32)
        tl.store(t_ptr + 3 * i, z, mask=zm)
        tl.store(t_ptr + 3 * i + 1, z, mask=zm)
        tl.store(t_ptr + 3 * i + 2, z, mask=zm)


@triton.jit
def _gate_route_kernel(
    x_ptr,
    p_ptr,
    b_ptr,
    wo_ptr,
    io_ptr,
    route_scale,
    tiles_ptr,
    np_ptr,
    rows_ptr,
    wsel_ptr,
    pos_ptr,
    e0,
    NL,
    MAXT13,
    MAXT2,
    q_ptr,
    s_ptr,
    n_entries,
    cnt_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    NQ: tl.constexpr,
    KTOP: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BM13: tl.constexpr,
    BM2: tl.constexpr,
    NLP: tl.constexpr,
    PB: tl.constexpr,
    TB: tl.constexpr,
    QB: tl.constexpr,
):
    """Programs [0, NQ): the activation quant of x (the router input = the MoE input). Programs [NQ, NQ + T): one
    token each, the router epilogue, then a release bump of counter 1; the LAST arriver (old == T - 1) re-reads all
    tokens' indices / weights (.cg) and builds the routing pack (histogram, tile tables scattered per expert, tl.sort
    placement), then resets the counter. PDL: the wait is the first statement of every program; the early trigger
    lets the persistent launch start, whose own wait returns only after this whole grid completed."""
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    KB: tl.constexpr = K // 32
    if pid < NQ:
        qi = pid.to(tl.int64) * QB + tl.arange(0, QB)
        qv = qi < n_entries
        qr = qi // KB
        qkb = qi - qr * KB
        qc = tl.arange(0, 32)
        qoffs = qr[:, None] * K + qkb[:, None] * 32 + qc[None, :]
        qm = qv[:, None]
        qx = tl.load(x_ptr + qoffs, mask=qm, other=0.0).to(tl.float32)
        qamax = tl.maximum(tl.max(tl.abs(qx), axis=1), 1e-4)
        qe = _pow2_ceil_exp(qamax * _INV_FP8_MAX)
        qs = (qe << 23).to(tl.float32, bitcast=True)
        qq = tl.math.div_rn(qx, qs[:, None])
        qq = tl.minimum(tl.maximum(qq, -448.0), 448.0)
        q8 = qq.to(tl.float8e4nv)
        tl.store(q_ptr + qoffs, q8, mask=qm)
        tl.store(s_ptr + qi, tl.where(qv, qe, 0).to(tl.uint8), mask=qv)
    else:
        T = M
        t = (pid - NQ).to(tl.int64)
        _topk_token(p_ptr, b_ptr, wo_ptr, io_ptr, route_scale, t, T, N, SPLIT, KTOP, KP, BLOCK_E)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + 1, 1, sem="acq_rel", scope="gpu")
        if old == T - 1:
            # ---- the last token's CTA: the routing pack, in one program ----
            P = T * KTOP
            jj = tl.arange(0, NLP)
            pp = tl.arange(0, PB)
            pm_ = pp < P
            loc = (tl.load(io_ptr + pp, mask=pm_, other=0, cache_modifier=".cg") - e0).to(tl.int32)
            rkey = tl.where(pm_ & (loc >= 0) & (loc < NL), loc, NL)
            cnt = tl.histogram(rkey, NLP)
            cnt = tl.where(jj < NL, cnt, 0)
            start = tl.cumsum(cnt, axis=0) - cnt
            tl.store(np_ptr, tl.sum(cnt, axis=0))
            _route_tiles(tiles_ptr, MAXT13, cnt, start, jj, BM13, TB)
            _route_tiles(tiles_ptr + 3 * MAXT13, MAXT2, cnt, start, jj, BM2, TB)
            srt = tl.sort(rkey * PB + pp)  # unique values: = the stable sort by key
            f = srt % PB  # flat pair at sorted position pp
            local = (srt // PB) < NL
            tl.store(pos_ptr + f, tl.where(local, pp, -1), mask=f < P)
            tl.store(rows_ptr + pp, (f // KTOP).to(tl.int32), mask=local)
            tl.store(
                wsel_ptr + pp,
                tl.load(wo_ptr + f, mask=local, other=0.0, cache_modifier=".cg").to(tl.float32),
                mask=local,
            )
            tl.store(cnt_ptr + 1, 0)


# (bound, (BM, BN, BK, SPLIT, num_warps, num_stages)) per token-count bucket (upper bound inclusive): tuned on
# the 384 x 5120 router, RTX PRO 6000 (engine gate_gemm_tune.py job 405; the 32 / 128 buckets re-tuned in job 2325).
GATE_GEMM_CONFIGS = (
    (16, (16, 32, 128, 10, 4, 3)),
    (32, (16, 16, 64, 10, 2, 4)),
    (64, (32, 64, 64, 10, 4, 3)),
    (128, (64, 64, 64, 10, 8, 4)),
)
MAX_ROWS = GATE_GEMM_CONFIGS[-1][0]
MAX_EXPERTS = 512  # one program holds a token's scores (BLOCK_E lanes)
COUNTER_WORDS = 2  # the epilogue's arrival counter (word 1), zero between launches


def gate_gemm_config(m: int):
    for bound, cfg in GATE_GEMM_CONFIGS:
        if m <= bound:
            return cfg
    raise ValueError(f"{m} rows: the decode router serves at most {MAX_ROWS}")


def fold_warps(t: int) -> int:
    """_gate_route_kernel's warps (engine fer_warps, job 4376). Bits do not depend on it."""
    return 2 if t <= 32 else 4


def gate_route(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    e0: int,
    n_local: int,
    counter: torch.Tensor,
):
    """-> (weights [T, k] FP32, indices [T, k] int64, RouteDecode) in two launches. x [T, D] BF16 (the MoE input:
    the pack quantizes it), w [E, D] BF16, bias [E] FP32, counter int32 [>= COUNTER_WORDS] zeros (reset in-kernel).
    The pack places the pairs of local experts [e0, e0 + n_local) for czie_persist.persist_rows."""
    t, k = x.shape
    e = w.shape[0]
    dev = x.device
    bm13, _, bm2, _ = decode_plan(t, topk)
    bm, bn, bk, split, warps, stages = gate_gemm_config(t)
    p = torch.empty(split, t, e, dtype=torch.float32, device=dev)
    _gate_gemm_kernel[(triton.cdiv(t, bm), triton.cdiv(e, bn), split)](
        x, w, p, t, N=e, K=k, K_SPLIT=k // split, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    weights = torch.empty(t, topk, dtype=torch.float32, device=dev)
    indices = torch.empty(t, topk, dtype=torch.int64, device=dev)
    pp, mt13, mt2 = route_shapes(t, topk, n_local, bm13, bm2)
    tiles = torch.empty(3 * (mt13 + mt2), dtype=torch.int32, device=dev)
    n_pairs = torch.empty(1, dtype=torch.int32, device=dev)
    pos = torch.empty(pp, dtype=torch.int32, device=dev)
    rows = torch.empty(pp, dtype=torch.int32, device=dev)
    wsel = torch.empty(pp, dtype=torch.float32, device=dev)
    xq = torch.empty(t, k, dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty(t, k // 32, dtype=torch.uint8, device=dev)
    qb = routeq_qb(t)
    n = t * (k // 32)
    nq = triton.cdiv(n, qb)
    _gate_route_kernel[(nq + t,)](
        x, p, bias, weights, indices, float(route_scale), tiles, n_pairs, rows, wsel, pos, e0, n_local, mt13, mt2,
        xq, xs, n, counter, t,
        N=e, K=k, SPLIT=split, NQ=nq, KTOP=topk, KP=8, BLOCK_E=triton.next_power_of_2(e), BM13=bm13, BM2=bm2,
        NLP=triton.next_power_of_2(n_local + 1), PB=max(triton.next_power_of_2(pp), 128), TB=64, QB=qb,
        num_warps=fold_warps(t), num_stages=stages, launch_pdl=True,
    )  # fmt: skip
    rd = RouteDecode(
        rows, wsel, pos, tiles[: 3 * mt13], mt13, tiles[3 * mt13 :], mt2, n_pairs, xq, xs
    )
    return weights, indices, rd
