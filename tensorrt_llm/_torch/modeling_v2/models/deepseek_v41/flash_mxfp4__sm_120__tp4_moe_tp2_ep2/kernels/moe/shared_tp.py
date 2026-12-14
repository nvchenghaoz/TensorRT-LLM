# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert at 9..128 rows, as a bf16 partial of the full [M, H] output.

Ported from this model's earlier sm_120 implementation (the split-K MX GEMV with its folded reduce and the
dual-weight SwiGLU epilogue), at its served constants. Changed for this target: the weight scales are per row and 32
columns (UE8M0 bytes [rows, K/32]; the earlier one read 32x32 blocks), which the native block-scaled MMA takes as they
are; the gate and up GEMVs always run as one dual-weight launch (the earlier one ran two launches above 32 rows, with
the same partials); only the native block-scaled mainloop is kept.

S(x) = w2 @ qdq(swiglu(w1 @ qdq(x), w3 @ qdq(x))) is column-separable in the intermediate width, so this rank's
piece (q = 576 columns) gives a partial the layer's all-reduce completes (accumulated in FP32, rounded once to bf16).

  * _gemv13: x [M, K] BF16 -> h [M, q] BF16, one launch over both weights: every CTA quantizes its x[:, k-slice]
    (1x32 blocks, amax clamp 1e-4, s = 2**ceil(log2(amax * fp32(1/448))), clamp +-448, E4M3 RNE) and runs the
    native block-scaled MMA (tl.dot_scaled) over its K slice; the SPLIT partials of gate and up go to a [2S, M, q]
    FP32 scratch. FOLD (M <= 32): the last of a tile's 2 * SPLIT CTAs (self-resetting int32 counter) sums each
    side's partials in index order, rounds g and u to BF16 and stores bf16(swiglu(g, u)); else _reduce_swiglu does
    the same in a second launch.
  * _w2_part: h [M, q] @ w2[:, piece]^T -> [M, H], FP32 accumulate, one bf16 rounding (h quantized in the
    prologue as above), unsplit.

PDL: the GEMV launches with the programmatic attribute, prefetches its first weight k-step into L2 before
griddepcontrol.wait and triggers right after it; _reduce_swiglu waits first. _w2_part is a plain launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice

# fp32(1/448), materialized next to FP32 operands.
_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)


@triton.jit
def _pow2_ceil_exp(v):
    """Biased exponent of 2**ceil(log2(v)) for positive normal FP32 v (int32)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def _swiglu_math(g, u, limit, CLAMP: tl.constexpr):
    """Clamped SwiGLU in FP32: u clamped to [-limit, limit], g from above; silu(g) = g / (1 + exp(-g))
    with libdevice exp and an IEEE division (torch's CUDA op order)."""
    if CLAMP:
        u = tl.minimum(tl.maximum(u, -limit), limit)
        g = tl.minimum(g, limit)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    return silu * u


MAX_ROWS = 128
W2_BK = 64  # 576 = 9 x 64
# (BN, warps, stages) for the w2 piece [5120, 576] per BM (graph replay, weights streamed
# from DRAM: unsplit wins at every M, 3.25 | 4.55 | 9.26 us at M = 8 | 32 | 128).
W2_CFG = {16: (32, 4, 3), 32: (64, 4, 3), 64: (32, 4, 3)}
# (BN, BK, SPLIT, warps, stages) for the w1 / w3 row pieces [576, 5120] per BM (M=8 10.73 us
# for w1 + w3 + reduce_swiglu vs the full weight's 11.06; M=32 12.42).
W13_CFG = {16: (32, 128, 8, 4, 3), 32: (32, 64, 8, 4, 4), 64: (32, 128, 8, 4, 3)}
# The folded reduce runs at BM <= 32 (at M = 32 / 17 the dual SwiGLU fold of this
# piece is 1.3 / 2.0 us faster than the GEMVs + reduce_swiglu); RR rows per chunk of the last CTA's reduce loop.
FOLD_MAX_BM = 32
FOLD_RR = 16
COUNTER_WORDS = (
    MAX_ROWS // 16
) * 64  # one per (m tile, n tile) of a folded launch, zero between launches
_SW_BLOCK = 1024


def _bm(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


@triton.jit
def _mx_quant_tile(x):
    """x FP32 [BM, BK] (masked rows loaded as 0) -> E4M3 codes [BM, BK] and int32 biased UE8M0 exponents
    [BM, BK // 32]."""
    BM: tl.constexpr = x.shape[0]
    BK: tl.constexpr = x.shape[1]
    KB: tl.constexpr = BK // 32
    x3 = tl.reshape(x, [BM, KB, 32])
    amax = tl.maximum(tl.max(tl.abs(x3), axis=2), 1e-4)  # [BM, KB]
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 1/s, exact
    q = x3 * inv[:, :, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q8 = tl.reshape(q.to(tl.float8e4nv), [BM, BK])
    return q8, e


@triton.jit
def _pf_weights(w_ptr, ws_ptr, n0, WSTR, WSK, k_lo, k_hi, BN: tl.constexpr, BK: tl.constexpr):
    """L2 prefetch of the first k-step of w[n0:n0+BN, k_lo:] (one bulk prefetch per row; BK >= 64 bytes, so 16-byte
    aligned sizes and addresses) and of its scale bytes. Reads nothing into registers."""
    k_end = tl.minimum(k_hi, k_lo + BK)
    rn = n0 + tl.arange(0, BN)
    nb = tl.zeros([BN], dtype=tl.int32) + (k_end - k_lo)
    wp = w_ptr + rn.to(tl.int64) * WSTR + k_lo
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [wp, nb],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    sp = ws_ptr + rn.to(tl.int64) * WSK + k_lo // 32
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [sp],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _gemv13_kernel(
    x_ptr,
    w1_ptr,
    s1_ptr,
    w3_ptr,
    s3_ptr,
    p_ptr,
    o_ptr,
    c_ptr,
    M,
    N,
    K,
    WSTR,
    WSK,
    k_per_split,
    limit,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    FOLD: tl.constexpr,
    RR: tl.constexpr,
    CLAMP: tl.constexpr,
):
    """grid (2 * N/BN, SPLIT, cdiv(M, BM)): CTAs pid_n < N/BN run w1 (gate), the others w3 (up) on tile
    pid_n - N/BN; partials at split index pid_k (gate) / SPLIT + pid_k (up) of a [2S, M, N] FP32 scratch. Weights
    E4M3 [N, K] (row stride WSTR) with per-row 1x32 UE8M0 scales [N, K/32] (row stride WSK)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    NT = N // BN
    w_ptr = w1_ptr
    ws_ptr = s1_ptr
    pk = pid_k
    if pid_n >= NT:
        w_ptr = w3_ptr
        ws_ptr = s3_ptr
        pid_n = pid_n - NT
        pk = pid_k + SPLIT
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    _pf_weights(
        w_ptr, ws_ptr, pid_n * BN, WSTR, WSK, k_lo, k_hi, BN, BK
    )  # weights only before the wait
    tl.extra.cuda.gdc_wait()  # every CTA, before any activation read or any write
    tl.extra.cuda.gdc_launch_dependents()  # early trigger right after the wait
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    KB: tl.constexpr = BK // 32
    rb = tl.arange(0, KB)
    rk = tl.arange(0, BK)
    xrow = x_ptr + rm[:, None].to(tl.int64) * K
    rnw = pid_n * BN + tl.arange(0, BN)
    wrow = w_ptr + rnw[:, None].to(tl.int64) * WSTR
    srow = ws_ptr + rnw[:, None].to(tl.int64) * WSK
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        x = tl.load(xrow + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
        q8, e = _mx_quant_tile(x)
        wt = tl.load(wrow + (k0 + rk)[None, :])
        sw = tl.load(srow + (k0 // 32 + rb)[None, :])
        acc = tl.dot_scaled(q8, e.to(tl.uint8), "e4m3", tl.trans(wt), sw, "e4m3", acc=acc)
    om = mmask[:, None]
    rn = pid_n * BN + tl.arange(0, BN)
    pptr = p_ptr + (pk * M + rm[:, None]).to(tl.int64) * N + rn[None, :]
    tl.store(pptr, acc, mask=om)
    if FOLD:
        # Every CTA of the (n, m) tile (both weights, every split) stores its partial, then bumps the tile's int32
        # counter once (acq_rel, gpu scope). The CTA that sees the last arrival sums each side's partials in index
        # order (acc = p[0]; acc += p[i]), rounds g and u to BF16, stores bf16(swiglu(g, u)), resets the counter.
        tl.debug_barrier()
        tile = pid_m * NT + pid_n
        LAST: tl.constexpr = 2 * SPLIT - 1
        old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if old == LAST:
            MN = M * N
            r_hi = tl.minimum(M - pid_m * BM, BM)
            for r0 in range(0, r_hi, RR):
                rr = pid_m * BM + r0 + tl.arange(0, RR)
                mk = (rr < M)[:, None]
                pb = p_ptr + rr[:, None].to(tl.int64) * N + rn[None, :]
                ob = o_ptr + rr[:, None] * N + rn[None, :]
                g = tl.load(pb, mask=mk, other=0.0, cache_modifier=".cg")
                for i in tl.static_range(1, SPLIT):
                    g += tl.load(pb + i * MN, mask=mk, other=0.0, cache_modifier=".cg")
                u = tl.load(pb + SPLIT * MN, mask=mk, other=0.0, cache_modifier=".cg")
                for i in tl.static_range(1, SPLIT):
                    u += tl.load(pb + (SPLIT + i) * MN, mask=mk, other=0.0, cache_modifier=".cg")
                g = g.to(tl.bfloat16).to(tl.float32)
                u = u.to(tl.bfloat16).to(tl.float32)
                h = _swiglu_math(g, u, limit, CLAMP)
                tl.store(ob, h.to(tl.bfloat16), mask=mk)
            tl.store(c_ptr + tile, 0)


@triton.jit
def _reduce_swiglu_kernel(
    p_ptr, out_ptr, n, limit, S: tl.constexpr, CLAMP: tl.constexpr, BLOCK: tl.constexpr
):
    """out = bf16(swiglu(bf16(sum_s p[s]), bf16(sum_s p[S + s]))) over the flat [M * N], sums in index order."""
    tl.extra.cuda.gdc_wait()  # first statement, every CTA
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(p_ptr + offs, mask=m, other=0.0)
    for i in tl.static_range(1, S):
        g += tl.load(p_ptr + i * n + offs, mask=m, other=0.0)
    u = tl.load(p_ptr + S * n + offs, mask=m, other=0.0)
    for i in tl.static_range(1, S):
        u += tl.load(p_ptr + (S + i) * n + offs, mask=m, other=0.0)
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    h = _swiglu_math(g, u, limit, CLAMP)
    tl.store(out_ptr + offs, h.to(tl.bfloat16), mask=m)


@triton.jit
def _w2_part_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    M,
    N,
    K,
    WSTR,
    WSK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """y [M, N] = qdq(x) @ w^T (FP32 accumulate, stored in y's dtype), x [M, K] BF16 quantized in the prologue (1x32),
    w E4M3 [N, K] (row stride WSTR) with per-row 1x32 UE8M0 scales (row stride WSK)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    KB: tl.constexpr = BK // 32
    rb = tl.arange(0, KB)
    rk = tl.arange(0, BK)
    rnw = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    xrow = x_ptr + rm[:, None].to(tl.int64) * K
    wrow = w_ptr + rnw[:, None].to(tl.int64) * WSTR
    srow = ws_ptr + rnw[:, None].to(tl.int64) * WSK
    for k0 in range(0, K, BK):
        x = tl.load(xrow + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
        q8, e = _mx_quant_tile(x)
        wt = tl.load(wrow + (k0 + rk)[None, :])
        sw = tl.load(srow + (k0 // 32 + rb)[None, :])
        acc = tl.dot_scaled(q8, e.to(tl.uint8), "e4m3", tl.trans(wt), sw, "e4m3", acc=acc)
    yp = y_ptr + rm[:, None].to(tl.int64) * N + rnw[None, :]
    tl.store(yp, acc.to(y_ptr.dtype.element_ty), mask=mmask[:, None])


def shared_tp_partial(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w3: torch.Tensor,
    s3: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    limit: float,
    counters: torch.Tensor,
) -> torch.Tensor:
    """bf16 [M, H] partial of the shared expert's piece: x [M, H] BF16 contiguous (M <= MAX_ROWS); w1 / w3 E4M3
    [q, H] row views (unit column stride), s1 / s3 their per-row 1x32 UE8M0 bytes [q, H/32]; w2 E4M3 [H, q] (a
    column view: row stride >= q), s2 [H, q/32]; counters int32 [>= COUNTER_WORDS] zeros (reset in-kernel). Two
    launches at M <= 32, else three."""
    m, k = x.shape
    n = w1.shape[0]
    bm = _bm(m)
    bn, bk, split, warps, stages = W13_CFG[bm]
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)
    fold = bm <= FOLD_MAX_BM
    part = torch.empty((2 * split, m, n), device=x.device, dtype=torch.float32)
    h = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    _gemv13_kernel[(2 * (n // bn), split, triton.cdiv(m, bm))](
        x, w1, s1.view(torch.uint8), w3, s3.view(torch.uint8), part, h, counters, m, n, k, w1.stride(0),
        s1.stride(0), kps, float(limit),
        BM=bm, BN=bn, BK=bk, SPLIT=split, FOLD=fold, RR=min(FOLD_RR, bm), CLAMP=limit > 0,
        num_warps=warps, num_stages=stages, launch_pdl=True,
    )  # fmt: skip
    if not fold:
        mn = m * n
        _reduce_swiglu_kernel[(triton.cdiv(mn, _SW_BLOCK),)](
            part, h, mn, float(limit), S=split, CLAMP=limit > 0, BLOCK=_SW_BLOCK, launch_pdl=True
        )
    nout = w2.shape[0]
    bn2, warps2, stages2 = W2_CFG[bm]
    y = torch.empty((m, nout), device=x.device, dtype=torch.bfloat16)
    _w2_part_kernel[(nout // bn2, triton.cdiv(m, bm))](
        h, w2, s2.view(torch.uint8), y, m, nout, n, w2.stride(0), s2.stride(0),
        BM=bm, BN=bn2, BK=W2_BK, num_warps=warps2, num_stages=stages2,
    )  # fmt: skip
    return y
