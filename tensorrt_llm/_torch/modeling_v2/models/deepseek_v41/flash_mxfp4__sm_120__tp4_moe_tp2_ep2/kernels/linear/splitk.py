# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M (decode) FP8 linear: BF16 x [M, K] @ E4M3 W [N, K]^T (RAW 32x32 UE8M0 block scales) -> BF16, and the same
GEMM with its split-K reduce and an RMSNorm in one epilogue launch.

Ported from cz-inference-engine's recipes/deepseek_v41/kernels/linear_fp8_smallm.py and kernels/linear_epi.py (main
04989526) through the DeepSeek-V4.1-Flash-1017 SM120 ModelCore (``ops/linear/linear_fp8_smallm.py``,
``linear_epi.py``, ``pdl.py``), with the engine's shipped switches as constants and only the attention's paths kept:
the plain GEMM and the reduce + RMSNorm epilogue (the shared expert's SwiGLU / widen epilogues and the debug dumps are
not here).

One Triton split-K GEMM with the activation quantization fused into its prologue, then (split > 1) one fixed-order
reduce of the FP32 partials: folded into the GEMM launch at BM = 16 (the last split CTA of a tile, found with one
int32 atomic per CTA on a self-resetting counter, sums the partials in index order; see ``counters``), or as a second
launch (``_splitk_reduce_kernel``, or ``_reduce_norm_kernel`` with the RMSNorm). No float atomics: the result does not
depend on CTA scheduling, so graph replays are bitwise reproducible beside any concurrent stream.

Numerics (the reference's math, summed in another order):
  * each CTA quantizes its x[:, k-slice] exactly as quant.quant_act does (1x32 blocks, amax clamp 1e-4,
    s = 2**ceil(log2(amax * fp32(1/448))) from the exponent bits, clamp +-448, E4M3 RNE), computing x / s as
    x * (1/s): s is a power of two, so the codes and UE8M0 scales are bitwise quant_act's;
  * MX mainloop (every TUNED row): tl.dot_scaled over the [BM, BN] tile per k-step on E4M3 codes and UE8M0 bytes (the
    32x32 weight scale broadcast to its rows); every product is exact, FP32 accumulation per CTA over its K slice,
    then the S partials summed in index order 0..S-1, one BF16 rounding;
  * BF16 mainloop (untuned shapes): the weight's 32x32 block scale is folded into the activation
    (A = code_x * 2^ex * 2^ew, exact in BF16; B = the raw E4M3 code, exact in BF16): the same exact products.

PDL (the engine's rules): the GEMM launches with the programmatic attribute; every CTA first L2-prefetches the first
k-step of its weight tile (and its block-scale rows), then griddepcontrol.wait, then launch_dependents. Only weights
are touched before the wait. Two shapes launch without the attribute (``NO_PDL``: measured slower with it).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import counters as _counters
from .mx_kstep import _mx_kstep, _mx_quant_tile, _mx_w_tile
from .quant import _INV_FP8_MAX, _pow2_ceil_exp
from .rmsnorm import _eps, _inv, _norm_row, _warps, rmsnorm

MAX_M = 32  # BM 16 / 32 tiles

# ---- PDL + pre-wait L2 weight prefetch ---------------------------------------------------------------------------
# (N, K, BM) launched without the PDL attribute: at BM = 32 these lost with PDL (engine
# experiments/czeo/pdl_prefetch_probe.py, TP4 rank, graph replay over 24 layer copies; wkv +8.5%, wo_b +3.8%).
NO_PDL: frozenset = frozenset({(512, 5120, 32), (5120, 2048, 32)})
# the PDL launch: wait, then trigger right after it (the engine's EARLY trigger); the first k-step of the CTA's weight
# tile prefetched into L2 before the wait
_PDL_KW = {"USE_PDL": True, "launch_pdl": True, "PDL_PF": True}


def pdl_kwargs(n: int, k: int, bm: int) -> dict:
    """Triton kwargs of the GEMM's launch at (N, K, BM)."""
    return {} if (n, k, bm) in NO_PDL else _PDL_KW


def wait_kwargs(n: int, k: int, bm: int) -> dict:
    """Kwargs of a successor of the GEMM at (N, K, BM) (its entry wait plus the attribute): only when that GEMM
    itself launches with PDL (an edge whose primary never triggers early costs time: engine job 1068)."""
    return {} if (n, k, bm) in NO_PDL else {"USE_PDL": True, "launch_pdl": True}


@triton.jit
def _pf_weights(w_ptr, ws_ptr, n0, K, WSK, k_lo, k_hi, BN: tl.constexpr, BK: tl.constexpr):
    """L2 prefetch of w[n0:n0+BN, k_lo:k_lo+BK] (one bulk prefetch per row; multiples of BK >= 64 bytes, so 16-byte
    aligned sizes and addresses) and of the block-scale bytes. Reads nothing into registers."""
    k_end = tl.minimum(k_hi, k_lo + BK)
    rn = n0 + tl.arange(0, BN)
    nb = tl.zeros([BN], dtype=tl.int32) + (k_end - k_lo)
    wp = w_ptr + rn.to(tl.int64) * K + k_lo
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [wp, nb],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    sp = ws_ptr + (n0 // 32 + tl.arange(0, BN // 32)).to(tl.int64) * WSK + k_lo // 32
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [sp],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wsub(xq, ws_ptr, w_ptr, nb, kb, rk, k0, K, WSK, BM: tl.constexpr, BK: tl.constexpr):
    """A (x code * 2^ex * 2^ew, BF16 [BM, BK]) and B^T (weight codes, BF16 [BK, 32]) for weight rows
    32*nb .. 32*nb+31."""
    sw = tl.load(ws_ptr + nb * WSK + kb).to(tl.int32)  # [KB] UE8M0
    f = (sw << 23).to(tl.float32, bitcast=True)
    a = tl.reshape((xq * f[None, :, None]).to(tl.bfloat16), (BM, BK))
    rn = nb * 32 + tl.arange(0, 32)
    w = tl.load(w_ptr + rn[:, None].to(tl.int64) * K + (k0 + rk)[None, :]).to(tl.bfloat16)
    return a, tl.trans(w)


@triton.jit
def _lin_fp8_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    p_ptr,
    o_ptr,
    c_ptr,
    M,
    N,
    K,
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
    USE_PDL: tl.constexpr = False,
    PDL_PF: tl.constexpr = False,
):
    """MX: the k-loop runs the native block-scaled MMA (mx_kstep.py); its accumulator is split into acc0..acc3 after
    the loop, so the epilogue below is unchanged. FOLD: the last split CTA of a tile sums the partials (see the
    module docstring) and stores bf16 of the sum."""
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
    xrow = x_ptr + rm[:, None, None].to(tl.int64) * K
    if MX:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        xrow2 = x_ptr + rm[:, None].to(tl.int64) * K
        rnw = pid_n * BN + tl.arange(0, BN)
        for k0 in range(k_lo, k_hi, BK):
            x = tl.load(xrow2 + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            q8, e = _mx_quant_tile(x)
            wt, sw = _mx_w_tile(w_ptr, ws_ptr, rnw, k0, K, WSK, BK, 0)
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
            # ---- activation tile, quantized as quant._fp8_quant_kernel (bitwise codes and scales) ----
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
    rn = pid_n * BN + tl.arange(0, 32)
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
            # Every split CTA of the (n, m) tile stores its partial, then bumps the tile's int32 counter once
            # (acq_rel, gpu scope). The CTA that sees the last count sums the partials in index order
            # (acc = p[0]; acc += p[i]), exactly as _splitk_reduce_kernel does, rounds once, resets the counter.
            tl.debug_barrier()
            tile = pid_m * tl.num_programs(0) + pid_n
            old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if old == SPLIT - 1:
                # runtime loop over RR-row chunks of the tile's valid rows: the SPLIT loads of one chunk are
                # unrolled (issued together), chunks are not, so the reduce's registers stay an RR-row tile's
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


@triton.jit
def _splitk_reduce_kernel(
    p_ptr, o_ptr, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr, PDL_TRIGGER: tl.constexpr = False
):
    """out = bf16(sum_{s=0..S-1} p[s]) in index order (fixed, scheduling-independent). PDL_TRIGGER: trigger the next
    (PDL-launched) GEMM at entry, so its pre-wait weight prefetch overlaps this reduce."""
    if PDL_TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < MN
    acc = tl.load(p_ptr + offs, mask=m, other=0.0)
    for i in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + i * MN + offs, mask=m, other=0.0)
    tl.store(o_ptr + offs, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _reduce_norm_kernel(
    p_ptr,
    w_ptr,
    xb_ptr,
    out_ptr,
    M,
    D,
    sx,
    so,
    inv_d,
    eps,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """rmsnorm(bf16(sum_s p[s])) per row: the BF16 row is written to a scratch row and re-read with rmsnorm's load
    expression, BLOCK and num_warps, so the FP32 row feeding _norm_row is laid out as rmsnorm's (bitwise the unfused
    chain). It triggers the next GEMM (Q-B) at entry."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # first statement, every CTA
    tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    MD = M * D
    acc = tl.load(p_ptr + row * D + offs, mask=m, other=0.0)
    for i in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + i * MD + row * D + offs, mask=m, other=0.0)
    tl.store(xb_ptr + row * sx + offs, acc.to(tl.bfloat16), mask=m)
    tl.debug_barrier()  # the CTA's BF16 row is visible to all its threads
    xf = tl.load(xb_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    _norm_row(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, eps, row)


# (N, K, BM) -> (BN, BK, SPLIT, warps, stages, MX): one TP4 rank's attention projections, from the engine sweeps
# experiments/czeo/linear_smallm_sweep.py (job 600, graph replay, weights streamed from DRAM) and idea 331
# (linear_mx_dev.py, jobs 2151 / 2152: the MX mainloop wins at every shape and both BMs). Engine us/call
# (M=8 | M=32), BF16 mainloop -> MX. wq_a / wkv: the two row views of wq_a || wkv; wq_b: this rank's heads; wo_b: this
# rank's K columns. Other shapes (the replicated index Q-B, 4096 x 1280) take the BF16 mainloop at `pick`'s default.
TUNED: dict[tuple, tuple] = {
    # BM=16 (M <= 16), from M=8
    (1280, 5120, 16): (32, 64, 8, 4, 4, 1),  # wq_a   7.77 -> 7.19
    (512, 5120, 16): (32, 128, 16, 4, 3, 1),  # wkv    5.47 -> 4.90
    (8192, 1280, 16): (64, 128, 1, 4, 4, 1),  # wq_b   10.21 -> 9.53
    (5120, 2048, 16): (32, 64, 8, 4, 4, 1),  # wo_b   10.13 -> 9.85
    # BM=32 (16 < M <= 32), from M=32
    (1280, 5120, 32): (64, 64, 16, 4, 3, 1),  # 9.49 -> 8.66
    (512, 5120, 32): (32, 64, 16, 4, 4, 1),  # 6.67 -> 5.94
    (8192, 1280, 32): (64, 64, 2, 4, 3, 1),  # 12.53 -> 11.42
    (5120, 2048, 32): (128, 64, 8, 4, 4, 1),  # 12.29 -> 11.46
}
_RED_BLOCK = 512
# The fold (one launch) at BM = 16 only: it beats GEMM + reduce at every TP4 shape in graph replay (engine job 1281);
# at BM = 32 its last-CTA tail costs more than the reduce launch it removes.
FOLD_MAX_BM = 16
FOLD_RR = 16  # rows per chunk of the last CTA's reduce loop
_CFG: dict[tuple, tuple] = {}


def bm_of(m: int) -> int:
    return 16 if m <= 16 else 32


def _num_sms(dev) -> int:
    return torch.cuda.get_device_properties(dev).multi_processor_count


def config(m: int, n: int, k: int, dev) -> tuple:
    """(BM, BN, BK, SPLIT, k_per_split, warps, stages, grid, red_grid, mx) of an [m, k] x [n, k]^T call (cached)."""
    key = (m, n, k)
    c = _CFG.get(key)
    if c is not None:
        return c
    bm = bm_of(m)
    cfg = TUNED.get((n, k, bm))
    if cfg is None:  # untuned shape: the engine sweep's typical winner (BF16 mainloop)
        bn = 32
        bk = 128 if (bm <= 16 and k % 128 == 0) else 64
        warps, stages, mx = 4, 3, 0
        tiles = (n // bn) * triton.cdiv(m, bm)
        split = min(16, triton.cdiv(2 * _num_sms(dev), tiles))
    else:
        bn, bk, split, warps, stages, mx = cfg
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)  # no empty splits
    grid = (n // bn, split, triton.cdiv(m, bm))
    red = (triton.cdiv(m * n, _RED_BLOCK),)
    c = _CFG[key] = (bm, bn, bk, split, kps, warps, stages, grid, red, mx)
    return c


def supported(n: int, k: int) -> bool:
    """Shapes the kernel tiles: N a multiple of the widest tile, K of the widest k-step."""
    return n % 128 == 0 and k % 128 == 0


def _launch(x2, w, s, part, out, c, partials: bool) -> bool:
    """One GEMM launch; returns whether its reduce was folded into it."""
    bm, bn, bk, split, kps, warps, stages, grid, _, mx = c
    m, k = x2.shape
    n = w.shape[0]
    cnt = None
    if split > 1 and not partials and bm <= FOLD_MAX_BM and grid[0] * grid[2] <= _counters._TILES:
        cnt = _counters.counters(x2.device)
    fold = cnt is not None
    _lin_fp8_splitk_kernel[grid](
        x2,
        w,
        s,
        part,
        out,
        cnt if fold else out,
        m,
        n,
        k,
        s.shape[1],
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=split == 1,
        FOLD=fold,
        SPLIT=split if fold else 1,
        RR=min(FOLD_RR, bm),
        MX=bool(mx),
        **pdl_kwargs(n, k, bm),
        num_warps=warps,
        num_stages=stages,
    )
    return fold


def linear_fp8_smallm(x2: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """x2 [M, K] BF16 contiguous (M <= 32), w [N, K] E4M3 contiguous, s [N/32, K/32] raw UE8M0 bytes -> [M, N] BF16."""
    m, k = x2.shape
    n = w.shape[0]
    c = config(m, n, k, x2.device)
    split, red = c[3], c[8]
    out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    part = out if split == 1 else torch.empty((split, m, n), device=x2.device, dtype=torch.float32)
    fold = _launch(x2, w, s, part, out, c, partials=False)
    if split > 1 and not fold:
        _splitk_reduce_kernel[red](
            part,
            out,
            m * n,
            SPLIT=split,
            BLOCK=_RED_BLOCK,
            PDL_TRIGGER=True,
            num_warps=4,
        )
    return out


def linear_fp8_rmsnorm(
    x2: torch.Tensor, w: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """rmsnorm(linear_fp8_smallm(x2, w, s), weight, eps): the split-K reduce and the norm in one launch (split > 1),
    bitwise the unfused chain."""
    m, k = x2.shape
    d = w.shape[0]
    c = config(m, d, k, x2.device)
    bm, split = c[0], c[3]
    if split == 1:
        return rmsnorm(linear_fp8_smallm(x2, w, s), weight, eps)
    part = torch.empty((split, m, d), device=x2.device, dtype=torch.float32)
    _launch(x2, w, s, part, part, c, partials=True)
    out = torch.empty((m, d), dtype=torch.bfloat16, device=x2.device)
    xb = torch.empty((m, d), dtype=torch.bfloat16, device=x2.device)
    block = triton.next_power_of_2(d)
    _reduce_norm_kernel[(m,)](
        part,
        weight,
        xb,
        out,
        m,
        d,
        d,
        d,
        _inv(d),
        _eps(eps),
        SPLIT=split,
        BLOCK=block,
        **wait_kwargs(d, k, bm),
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out
