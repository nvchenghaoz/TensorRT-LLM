# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M (decode) BF16 linear: BF16 x [M, K] @ BF16 W [N, K]^T -> BF16 [M, N], 0 < M <= MAX_M (16), at the tuned
(N, K) of TUNED_K (the indexer's head-weight projection).

One Triton split-K GEMM (grid (N/BN, SPLIT, cdiv(M, BM)), tl.dot BF16 x BF16 with FP32 accumulation over each CTA's
K slice, FP32 partials [S, M, N]); the split-K reduce sums the S partials in index order and rounds to BF16 once,
folded into the GEMM launch: the last split CTA of a tile (found on a self-resetting counter, ``counters``) sums
them. No float atomics.
SPLIT and BK are fixed per (N, K) for every M, so each output row's FP32 chain is the same whatever M is.

Numerics: F.linear's math (FP32 accumulation, one BF16 rounding), summed in another order -> class 'reordered'.
small_n_gemv.py serves M <= 8; this covers M 9..16 at this shape (graph replay: weights_proj M = 12 4.01 vs cuBLAS
33.0 us, M = 16 4.31 vs 4.69).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import counters as _counters

MAX_M = 16  # BM = 16 tiles only: at 16 < M <= 32 cuBLAS ties or wins


@triton.jit
def _lin_bf16_splitk_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    o_ptr,
    c_ptr,
    M,
    N,
    K,
    k_per_split,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ONE: tl.constexpr,
    SPLIT: tl.constexpr,
    RR: tl.constexpr,
):
    """ONE: one split, the tile stored as bf16; else every split CTA stores its FP32 partial and the last one of the
    tile (found with one int32 atomic on a self-resetting counter) sums the partials in index order."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    xp = x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    wp = w_ptr + rn[None, :].to(tl.int64) * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        a = tl.load(xp + k0, mask=mmask[:, None], other=0.0)
        b = tl.load(wp + k0)
        acc = tl.dot(a, b, acc)
    om = mmask[:, None]
    if ONE:
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=om)
    else:
        tl.store(p_ptr + (pid_k * M + rm[:, None]).to(tl.int64) * N + rn[None, :], acc, mask=om)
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
                r = tl.load(pb, mask=mk, other=0.0, cache_modifier=".cg")
                for i in tl.static_range(1, SPLIT):
                    r += tl.load(pb + i * MN, mask=mk, other=0.0, cache_modifier=".cg")
                tl.store(o_ptr + rr[:, None] * N + rn[None, :], r.to(tl.bfloat16), mask=mk)
            tl.store(c_ptr + tile, 0)


# (N, K) -> (BK, SPLIT) fixed for every M; (N, K, BM) -> (BN, warps, stages). Only these shapes are served.
# From a graph-replay sweep of 8 layers with L2 flushed.
TUNED_K: dict[tuple, tuple] = {
    (32, 5120): (256, 20),  # indexer weights_proj (all 32 index heads)
}
TUNED_T: dict[tuple, tuple] = {
    (32, 5120, 16): (16, 4, 3),
}
_CFG: dict[tuple, tuple] = {}


def served(m: int, n: int, k: int) -> bool:
    return 0 < m <= MAX_M and (n, k) in TUNED_K


def pick(m: int, n: int, k: int) -> tuple:
    """(bm, bn, bk, split, kps, warps, stages, grid) of a served call."""
    bm = 16
    bk, split = TUNED_K[(n, k)]
    bn, warps, stages = TUNED_T[(n, k, bm)]
    assert n % bn == 0 and k % bk == 0, (n, k, bn, bk)
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)
    grid = (n // bn, split, triton.cdiv(m, bm))
    return bm, bn, bk, split, kps, warps, stages, grid


def linear_bf16_smallm(x2: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x2 [M, K] BF16 contiguous, w [N, K] BF16 contiguous, served(M, N, K) -> [M, N] BF16."""
    m, k = x2.shape
    n = w.shape[0]
    key = (m, n, k)
    c = _CFG.get(key)
    if c is None:
        c = _CFG[key] = pick(m, n, k)
    bm, bn, bk, split, kps, warps, stages, grid = c
    out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    folded = split > 1
    part = torch.empty((split, m, n), device=x2.device, dtype=torch.float32) if folded else out
    cnt = _counters.counters(x2.device, grid[0] * grid[2]) if folded else out
    _lin_bf16_splitk_kernel[grid](
        x2,
        w,
        part,
        out,
        cnt,
        m,
        n,
        k,
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=split == 1,
        SPLIT=split,
        RR=min(16, bm),
        num_warps=warps,
        num_stages=stages,
    )
    return out
