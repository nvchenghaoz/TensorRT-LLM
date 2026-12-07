# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts at 9..128 rows: ONE persistent w13 + SwiGLU + w2 launch on this rank's MXFP4 experts with FP32
per-pair output rows, and the deterministic per-token pair reduce.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/moe_fp4_decode_persist.py (_persist_kernel,
persist_gemms), kernels/moe_fp4.py (_pair_reduce_kernel), kernels/moe_fp4_decode.py (decode_plan, the routing pack)
and kernels/moe_fp4_mx.py (the 'small' MX_CFG bucket). Engine knobs fixed at their shipped values: prefetch off,
resident programs per SM from the compiled kernel, hs rows padded to 128 bytes with plain loads, w2 item = 2 x the
plan's BN, TMA weight tiles (czie landing 447: the served decode path at T <= 128, bitwise the pointer path). This
copy keeps only that served path: TensorRT-LLM's 128x4-swizzled scales read in place, TMA weight tiles, the routing
pack from the router's epilogue (czie_router.py); the pair reduce takes the shared expert's FP32 partial as its
addend and writes BF16.

The persistent kernel (G = SMs x resident programs per SM, each pulling tickets from an atomic counter):
  * tickets [0, n13): w13 items, pid = (tile * NB13 + nb) * SPLIT + s: g and u of one [BM, BN13] tile over the
    K range of split s, tl.dot_scaled e4m3 x e4m3 (the E2M1 weight widened in registers to E4M3 = v * 2^-6,
    scale byte + 6, exact). SPLIT > 1: FP32 partials to a workspace, one acq_rel int32 bump per CTA on the
    cell counter, the last of the SPLIT CTAs sums s = 0..SPLIT-1 in index order and runs the epilogue
    (g, u rounded to BF16, clamped SwiGLU, * route weight, BF16 round, 1x32 UE8M0 / E4M3 quant -> hq codes +
    hs exponent bytes), then bumps hready[tile] (release).
  * tickets [n13, n13 + n2): w2 items (tile-major), each acquire-spins until hready[tile] == NB13, then
    c[p, n] = sum_k hq[p, k] w2[e, n, k] (FP32 K-partial rows, expert-sorted pairs).
  Deadlock-free under any residency (a w2 item waits only on lower tickets held by running programs);
  self-resetting (the last program to exit zeroes the ticket, the exit counter and hready; the cell counters
  are reset by their completer). The control words are the caller's load-time buffer (``control_words``).
  * _pair_reduce: y[t] = (((0 + c[p1]) + c[p2]) + ...) + add[t] over token t's local pairs in increasing sorted
    position (= increasing local expert id), FP32, one BF16 rounding; no atomics.

Numerics (engine class "reordered" vs the reference moe_experts): every product is the reference's exact product
(qdq_fp8(x) x FP4 weight, power-of-two scales), FP32 accumulation in the tensor core, split-K summed in a fixed
order, no float atomics: bitwise reproducible across replays. The route weight scales the SwiGLU output before the
second quantization, as the reference does.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .czie_helpers import _e2m1x2_to_e4m3, _swiglu_q_tile, sf_kstep, sf_off

HDR = 32  # control words before hready: [0] ticket, [1] exit counter
_HDR = tl.constexpr(HDR)
HSS = 128  # hs row stride in bytes (rows padded to whole 128-byte lines: plain loads are safe)
W2NB = (
    2  # w2 item = W2NB x the plan's w2 BN (engine job 2418: BN2 128 beat 64 at every T; 256 spills)
)
N_ROUTED = 384  # routed experts of the model: the host-side plan bucket is T * top_k / N_ROUTED
# The +6 exponent shift of the E2M1 -> E4M3 widening is exact only for weight scale bytes <= 248 (scales <= 2^121).
MAX_WEIGHT_SCALE_BYTE = 248

# The engine's decode-size grouped tiles (moe_fp4_mx.MX_CFG["small"], below 20 rows per routed expert): BM16,
# BN64 / BK256 / 4 warps / 3 stages for w13 and w2 (engine jobs 787 / 820: no decode tile faster end to end).
SMALL_BM = 16
SMALL_CFG = dict(BN=64, BK=256, num_warps=4, num_stages=3)
SMALL_MAX_ROWS_PER_EXPERT = 20
# w13 split-K (engine ideas 226 / 377): S = 3 at T * top_k <= 191, S = 2 at <= 384, else 1.
SPLIT13_MAX_PAIRS = 384
SPLIT13 = 2
SPLIT13_SMALL_MAX_PAIRS = 191
SPLIT13_SMALL = 3


class RouteDecode(NamedTuple):
    """The routing pack of a decode step (czie_router.gate_route)."""

    rows: torch.Tensor  # [P] int32, token of sorted pair j (j < n_pairs)
    wsel: torch.Tensor  # [P] FP32, its route weight
    pos: torch.Tensor  # [P] int32, sorted position of flat pair f, -1 when not local
    tiles13: torch.Tensor  # [3 * mt13] int32 (expert, r0, r1)
    mt13: int
    tiles2: torch.Tensor  # [3 * mt2] int32
    mt2: int
    n_pairs: torch.Tensor  # [1] int32
    xq: torch.Tensor  # [T, D] E4M3
    xs: torch.Tensor  # [T, D/32] uint8 UE8M0


def decode_plan(t: int, ktop: int):
    """(bm13, cfg13, bm2, cfg2) of the engine's decode path for T tokens; w13 split-K S = 3 / 2 by T * top_k."""
    if t * ktop / N_ROUTED >= SMALL_MAX_ROWS_PER_EXPERT:
        raise ValueError(f"{t} rows are outside the decode tile bucket")
    c13 = dict(SMALL_CFG)
    c2 = dict(SMALL_CFG)
    if t * ktop <= SPLIT13_SMALL_MAX_PAIRS:
        c13["SPLIT"] = SPLIT13_SMALL
    elif t * ktop <= SPLIT13_MAX_PAIRS:
        c13["SPLIT"] = SPLIT13
    return SMALL_BM, c13, SMALL_BM, c2


def routeq_qb(t: int) -> int:
    """1x32 blocks per quant program of the router epilogue: 32 at T <= 64, else 128 (engine stage 0, job 2311)."""
    return 32 if t <= 64 else 128


def route_shapes(t: int, ktop: int, n_local: int, bm13: int, bm2: int):
    """(P, mt13, mt2): pair count and the two tile-table lengths (host ints from shapes only)."""
    p = t * ktop
    return p, triton.cdiv(p, bm13) + n_local, triton.cdiv(p, bm2) + n_local


def tiles(n_inter: int, hidden: int):
    """(BN13, BK13, BN2, BK2) of the persistent launch: the 'small' bucket's tiles, halved where the sharded widths
    do not divide (the engine's tile_fallback; this target's I = 1152 / H = 5120 give 64, 256, 128, 128)."""
    bn, bk = SMALL_CFG["BN"], SMALL_CFG["BK"]
    bn13, bk13 = bn, bk
    while hidden % bk13 and bk13 > 64:
        bk13 //= 2
    while n_inter % bn13 and bn13 > 32:
        bn13 //= 2
    bn2, bk2 = bn, bk
    while n_inter % bk2 and bk2 > 64:
        bk2 //= 2
    while hidden % bn2 and bn2 > 32:
        bn2 //= 2
    return bn13, bk13, bn2 * W2NB, bk2


def control_words(n_local: int, n_inter: int, max_rows: int, ktop: int) -> int:
    """Control words of the largest launch at up to ``max_rows`` rows: header, hready per tile, a split-K cell
    counter per (tile, w13 column block)."""
    mt = triton.cdiv(max_rows * ktop, SMALL_BM) + n_local
    nb13 = n_inter // tiles(n_inter, 1 << 20)[0]
    return HDR + mt + mt * nb13


def weight_descriptors(w13: torch.Tensor, w2: torch.Tensor):
    """Host TMA descriptors over the stored expert bytes ``[E * rows, K/2]`` (w13 uint8 [E, 2I, H/2], w2 uint8
    [E, H, I/2]) at the persistent kernel's tiles. Built once at load."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    e, rows13, kh13 = w13.shape
    _, rows2, kh2 = w2.shape
    bn13, bk13, bn2, bk2 = tiles(kh2 * 2, kh13 * 2)
    return (
        TensorDescriptor.from_tensor(w13.reshape(e * rows13, kh13), [bn13, bk13 // 2]),
        TensorDescriptor.from_tensor(w2.reshape(e * rows2, kh2), [bn2, bk2 // 2]),
    )


@triton.jit
def _widen(b, s, BN: tl.constexpr, BK: tl.constexpr):
    """[BN, BK/2] packed E2M1 bytes + [BN, BK/32] UE8M0 -> E4M3 [BN, BK] (k = 2*byte + nibble) and the scale
    bytes + 6 (E4M3 * 2^(s+6-127) = E2M1 * 2^(s-127) exactly)."""
    lo, hi = _e2m1x2_to_e4m3(b)
    w8 = tl.reshape(tl.join(lo, hi), [BN, BK]).to(tl.float8e4nv, bitcast=True)
    return w8, (s.to(tl.int32) + 6).to(tl.uint8)


@triton.jit
def _scales(s_ptr, s_base, k0):
    """[BN, BK/32] scale bytes of a weight tile at K offset k0: s_base = sf_off(e, rows, kq) at k = 0, plus
    sf_kstep(k0) (TensorRT-LLM's 128x4 blocks read in place)."""
    return tl.load(s_ptr + s_base + sf_kstep(k0))


@triton.jit
def _epi13(
    acc,
    acc2,
    pm,
    mmask,
    n,
    nb,
    h_ptr,
    hs_ptr,
    wsel_ptr,
    limit,
    N,
    HS,
    CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """w13 epilogue: g = acc, u = acc2 rounded to BF16 -> hq codes [P, N] and exponent bytes (row stride HS)."""
    o_off = pm[:, None].to(tl.int64) * N + n[None, :]
    wt = tl.load(wsel_ptr + pm, mask=mmask, other=0.0).to(tl.float32)
    q8, ex = _swiglu_q_tile(
        acc.to(tl.bfloat16).to(tl.float32),
        acc2.to(tl.bfloat16).to(tl.float32),
        wt,
        limit,
        CLAMP,
        BM,
        BN,
    )
    tl.store(h_ptr + o_off, q8, mask=mmask[:, None])
    ns = nb * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(hs_ptr + pm[:, None].to(tl.int64) * HS + ns[None, :], ex, mask=mmask[:, None])


@triton.jit
def _persist_kernel(
    a_ptr,
    as_ptr,
    rows_ptr,
    t13_ptr,
    w_desc,
    s13_ptr,
    h_ptr,
    hs_ptr,
    wsel_ptr,
    limit,
    N13,
    K13,
    NB13,
    W13R,
    W_R0,
    V_R0,
    ws_ptr,
    PN,
    KPS,
    t2_ptr,
    w2_desc,
    s2_ptr,
    o_ptr,
    N2,
    K2,
    NB2,
    ctl_ptr,
    MT,
    G,
    HS,
    CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN13: tl.constexpr,
    BK13: tl.constexpr,
    BN2: tl.constexpr,
    BK2: tl.constexpr,
    SPLIT: tl.constexpr,
    MTP: tl.constexpr,
    ST13: tl.constexpr,
    ST2: tl.constexpr,
):
    # w_desc: TMA descriptor over [E * W13R, K13/2]: w1 (gate) rows W_R0 + n and w3 (up) rows V_R0 + n of each
    # expert's W13R stored rows. s13_ptr: their scales (rows as the weight rows), sf_off + sf_kstep addressing.
    # PDL: the wait is the FIRST statement of every program, above the tile-table read, the ticket atomic, every
    # hready / cell-counter access and every load.
    tl.extra.cuda.gdc_wait()
    hr_ptr = ctl_ptr + _HDR
    cc_ptr = ctl_ptr + _HDR + MT  # split-K cell counters [MT * NB13]
    # valid tiles: the device-built table is compact ((0, 0, 0) past the last tile)
    ti = tl.arange(0, MTP)
    tr0 = tl.load(t13_ptr + 3 * ti + 1, mask=ti < MT, other=0)
    tr1 = tl.load(t13_ptr + 3 * ti + 2, mask=ti < MT, other=0)
    nv = tl.sum((tr1 > tr0).to(tl.int32), axis=0)
    n13 = nv * NB13 * SPLIT
    total = n13 + nv * NB2
    KS13 = K13 // 32
    KS2 = K2 // 32
    tk = tl.atomic_add(ctl_ptr, 1, sem="relaxed", scope="gpu")
    while tk < total:
        nxt = tl.atomic_add(ctl_ptr, 1, sem="relaxed", scope="gpu")  # next ticket, fetched early
        if tk < n13:
            # ---- w13 item ----
            if SPLIT > 1:
                s_k = tk % SPLIT
                cell = tk // SPLIT
            else:
                s_k = 0
                cell = tk
            tile = cell // NB13
            nb = cell - tile * NB13
            e = tl.load(t13_ptr + 3 * tile).to(tl.int64)
            r0 = tl.load(t13_ptr + 3 * tile + 1)
            r1 = tl.load(t13_ptr + 3 * tile + 2)
            pm = r0 + tl.arange(0, BM)
            mmask = pm < r1
            arow = tl.load(rows_ptr + pm, mask=mmask, other=0).to(tl.int64)
            n = (nb * BN13 + tl.arange(0, BN13)).to(tl.int64)
            kk = tl.arange(0, BK13)
            kq = tl.arange(0, BK13 // 32)
            a_ptrs = a_ptr + arow[:, None] * K13 + kk[None, :]
            as_ptrs = as_ptr + arow[:, None] * KS13 + kq[None, :]
            wsr = W_R0 + n
            vsr = V_R0 + n
            wrow = (e * W13R + W_R0 + nb * BN13).to(tl.int32)
            vrow = (e * W13R + V_R0 + nb * BN13).to(tl.int32)
            ws_base = sf_off(e, wsr[:, None], kq[None, :], W13R, KS13)
            vs_base = sf_off(e, vsr[:, None], kq[None, :], W13R, KS13)
            acc = tl.zeros([BM, BN13], dtype=tl.float32)
            acc2 = tl.zeros([BM, BN13], dtype=tl.float32)
            if SPLIT > 1:
                k_lo = s_k * KPS
                k_hi = tl.minimum(k_lo + KPS, K13)
            else:
                k_lo = 0
                k_hi = K13
            for k0 in tl.range(k_lo, k_hi, BK13, num_stages=ST13):
                a = tl.load(a_ptrs + k0)
                sa = tl.load(as_ptrs + k0 // 32)
                sw = _scales(s13_ptr, ws_base, k0)
                wb = w_desc.load([wrow, k0 // 2])
                w8, sw8 = _widen(wb, sw, BN13, BK13)
                acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w8), sw8, "e4m3", acc=acc)
                sv = _scales(s13_ptr, vs_base, k0)
                vb = w_desc.load([vrow, k0 // 2])
                v8, sv8 = _widen(vb, sv, BN13, BK13)
                acc2 = tl.dot_scaled(a, sa, "e4m3", tl.trans(v8), sv8, "e4m3", acc=acc2)
            if SPLIT > 1:
                p_off = pm[:, None].to(tl.int64) * N13 + n[None, :]
                pmask = mmask[:, None]
                tl.store(ws_ptr + s_k * PN + p_off, acc, mask=pmask)
                tl.store(ws_ptr + (SPLIT + s_k) * PN + p_off, acc2, mask=pmask)
                tl.debug_barrier()
                old = tl.atomic_add(cc_ptr + cell, 1, sem="acq_rel", scope="gpu")
                if old == SPLIT - 1:
                    r = tl.load(ws_ptr + p_off, mask=pmask, other=0.0, cache_modifier=".cg")
                    for i in tl.static_range(1, SPLIT):
                        r += tl.load(
                            ws_ptr + i * PN + p_off, mask=pmask, other=0.0, cache_modifier=".cg"
                        )
                    r2 = tl.load(
                        ws_ptr + SPLIT * PN + p_off, mask=pmask, other=0.0, cache_modifier=".cg"
                    )
                    for i in tl.static_range(1, SPLIT):
                        r2 += tl.load(
                            ws_ptr + (SPLIT + i) * PN + p_off,
                            mask=pmask,
                            other=0.0,
                            cache_modifier=".cg",
                        )
                    _epi13(
                        r,
                        r2,
                        pm,
                        mmask,
                        n,
                        nb,
                        h_ptr,
                        hs_ptr,
                        wsel_ptr,
                        limit,
                        N13,
                        HS,
                        CLAMP,
                        BM,
                        BN13,
                    )
                    tl.store(cc_ptr + cell, 0)
                    tl.debug_barrier()
                    tl.atomic_add(hr_ptr + tile, 1, sem="release", scope="gpu")
            else:
                _epi13(
                    acc,
                    acc2,
                    pm,
                    mmask,
                    n,
                    nb,
                    h_ptr,
                    hs_ptr,
                    wsel_ptr,
                    limit,
                    N13,
                    HS,
                    CLAMP,
                    BM,
                    BN13,
                )
                tl.debug_barrier()
                tl.atomic_add(hr_ptr + tile, 1, sem="release", scope="gpu")
        else:
            # ---- w2 item (A = hq rows p: contiguous sorted pairs) ----
            j = tk - n13
            tile2 = j // NB2
            nb2 = j - tile2 * NB2
            e2 = tl.load(t2_ptr + 3 * tile2).to(tl.int64)
            q0 = tl.load(t2_ptr + 3 * tile2 + 1)
            q1 = tl.load(t2_ptr + 3 * tile2 + 2)
            pm2 = q0 + tl.arange(0, BM)
            mmask2 = pm2 < q1
            arow2 = tl.where(mmask2, pm2, q0).to(tl.int64)
            n2 = (nb2 * BN2 + tl.arange(0, BN2)).to(tl.int64)
            kk2 = tl.arange(0, BK2)
            kq2 = tl.arange(0, BK2 // 32)
            w2row = (e2 * N2 + nb2 * BN2).to(tl.int32)
            s2_base = sf_off(e2, n2[:, None], kq2[None, :], N2, KS2)
            ready = tl.atomic_add(hr_ptr + tile2, 0, sem="acquire", scope="gpu")
            while ready < NB13:
                ready = tl.atomic_add(hr_ptr + tile2, 0, sem="acquire", scope="gpu")
            a2_ptrs = h_ptr + arow2[:, None] * K2 + kk2[None, :]
            as2_ptrs = hs_ptr + arow2[:, None] * HS + kq2[None, :]
            acc3 = tl.zeros([BM, BN2], dtype=tl.float32)
            for kz in tl.range(
                0, K2, BK2, num_stages=ST2
            ):  # (w2-only names: one type per name across branches)
                # hq rows (K2 bytes = whole 128-byte lines) and hs rows (padded to HS = 128 bytes) never share a
                # line with another tile's rows: no stale L1 line can be read
                a2v = tl.load(a2_ptrs + kz)
                sa2v = tl.load(as2_ptrs + kz // 32)
                s2v = _scales(s2_ptr, s2_base, kz)
                wb2 = w2_desc.load([w2row, kz // 2])
                w82, sw82 = _widen(wb2, s2v, BN2, BK2)
                acc3 = tl.dot_scaled(a2v, sa2v, "e4m3", tl.trans(w82), sw82, "e4m3", acc=acc3)
            o_off = pm2[:, None].to(tl.int64) * N2 + n2[None, :]
            tl.store(o_ptr + o_off, acc3.to(o_ptr.dtype.element_ty), mask=mmask2[:, None])
        tk = nxt
    # ---- exit: the last program resets the control words ----
    tl.debug_barrier()
    old_x = tl.atomic_add(ctl_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if old_x == G - 1:
        tl.store(hr_ptr + ti, tl.zeros([MTP], dtype=tl.int32), mask=ti < MT)
        tl.store(ctl_ptr, 0)
        tl.store(ctl_ptr + 1, 0)


@triton.jit
def _pair_reduce_kernel(
    pos_ptr,
    c_ptr,
    y_ptr,
    add_ptr,
    D,
    KTOP: tl.constexpr,
    KP: tl.constexpr,
    BD: tl.constexpr,
):
    """y[t, d] = (((0 + c[p1, d]) + c[p2, d]) + ...) + add[t, d] in FP32 over token t's local pair rows in increasing
    position (= increasing local expert id); no atomics. Stored in y's dtype (BF16: one RNE of the FP32 value)."""
    t = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    dm = d < D
    kk = tl.arange(0, KP)
    pos = tl.load(pos_ptr + t * KTOP + kk, mask=kk < KTOP, other=-1)
    BIG: tl.constexpr = 1 << 30
    pv = tl.where(pos >= 0, pos, BIG)
    acc = tl.zeros([BD], dtype=tl.float32)
    for _ in tl.static_range(KTOP):
        p = tl.min(pv, axis=0)
        pv = tl.where(pv == p, BIG, pv)
        # an absent slot loads +0.0: acc starts at +0.0 and can never be -0.0, so adding +0.0 is the identity
        c = tl.load(c_ptr + p.to(tl.int64) * D + d, mask=dm & (p < BIG), other=0.0)
        acc += c.to(tl.float32)
    acc = acc + tl.load(add_ptr + t * D + d, mask=dm, other=0.0)
    tl.store(y_ptr + t * D + d, acc.to(y_ptr.dtype.element_ty), mask=dm)


# ---- host side ---------------------------------------------------------------------------------------------

# Resident programs per SM of each compiled persistent kernel (constexpr key): measured from the first launch of that
# compilation (the engine's warm-up step runs it eagerly before any capture), 2 until then. The grid size does not
# change the result: every ticket's work and every reduction order are fixed by the tile tables.
_CPS: dict = {}
_SM: dict = {}


def _occupancy(ck, dev, num_warps) -> int:
    p = torch.cuda.get_device_properties(dev)
    regs = max(int(getattr(ck, "n_regs", 0) or 0), 1)
    meta = getattr(ck, "metadata", None)
    smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
    rpw = triton.cdiv(regs * 32, 256) * 256
    by_regs = int(getattr(p, "regs_per_multiprocessor", 65536)) // (rpw * num_warps)
    sm_smem = int(getattr(p, "shared_memory_per_multiprocessor", 102400))
    by_smem = sm_smem // (smem + 1024) if smem > 0 else 32
    by_thr = int(getattr(p, "max_threads_per_multi_processor", 1536)) // (32 * num_warps)
    return max(1, min(by_regs, by_smem, by_thr, 32))


def persist_rows(
    rd: RouteDecode,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    descs: tuple,
    limit: float,
    ctl: torch.Tensor,
    t: int,
    ktop: int,
) -> torch.Tensor:
    """w13 (+ SwiGLU qdq epilogue) and w2 in one persistent PDL launch -> c [P, D] FP32 K-partial rows of the sorted
    local pairs (rows >= n_pairs unwritten). w13 uint8 [E, 2I, H/2] (w3 = up rows [0, I), w1 = gate rows [I, 2I)),
    s13 / s2 the experts' 128x4-swizzled UE8M0 bytes, w2 uint8 [E, H, I/2]; descs = weight_descriptors(w13, w2);
    ctl the control words (int32 >= control_words(...), zeros, reset in-kernel)."""
    dev = rd.xq.device
    e, w13r, kh13 = w13.shape
    n13, k13 = w13r // 2, kh13 * 2
    n2, k2 = w2.shape[1], w2.shape[2] * 2
    bm, c13, _, c2 = decode_plan(t, ktop)
    bn13, bk13, bn2, bk2 = tiles(n13, k13)
    nb13, nb2 = n13 // bn13, n2 // bn2
    split, kps = c13.get("SPLIT", 1), k13
    if split > 1:
        nk = k13 // bk13
        kps = triton.cdiv(nk, min(split, nk)) * bk13
        split = triton.cdiv(k13, kps)
    mt = rd.mt13
    p = rd.rows.shape[0]
    hq = torch.empty(p, n13, dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty(p, HSS, dtype=torch.uint8, device=dev)
    ws = torch.empty((2 * split, p, n13), dtype=torch.float32, device=dev) if split > 1 else hq
    c = torch.empty(p, n2, dtype=torch.float32, device=dev)
    nw = c13["num_warps"]
    st13, st2 = c13["num_stages"], c2["num_stages"]
    key = (dev.index, bm, bn13, bk13, bn2, bk2, split, nw, st13, st2, limit > 0)
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    if di not in _SM:
        _SM[di] = torch.cuda.get_device_properties(di).multi_processor_count
    g = _SM[di] * _CPS.get(key, 2)
    ck = _persist_kernel[(g,)](
        rd.xq, rd.xs, rd.rows, rd.tiles13, descs[0], s13, hq, hs, rd.wsel, float(limit), n13, k13, nb13, w13r,
        n13, 0, ws, p * n13, kps, rd.tiles2, descs[1], s2, c, n2, k2, nb2, ctl, mt, g, HSS,
        CLAMP=limit > 0, BM=bm, BN13=bn13, BK13=bk13, BN2=bn2, BK2=bk2, SPLIT=split,
        MTP=max(triton.next_power_of_2(mt), 16), ST13=st13, ST2=st2,
        num_warps=nw, num_stages=st13, launch_pdl=True,
    )  # fmt: skip
    if key not in _CPS and not torch.cuda.is_current_stream_capturing() and ck is not None:
        _CPS[key] = _occupancy(ck, dev, nw)
    return c


def pair_reduce(pos: torch.Tensor, c: torch.Tensor, add: torch.Tensor, ktop: int) -> torch.Tensor:
    """bf16([sum of token t's pair rows of c in sorted order] + add[t]) [T, D]: pos int32 [T * ktop] (-1: not local),
    c FP32 [P, D], add FP32 [T, D]."""
    t, d = add.shape
    y = torch.empty(t, d, dtype=torch.bfloat16, device=c.device)
    bd = 1024
    _pair_reduce_kernel[(t, triton.cdiv(d, bd))](
        pos, c, y, add, d, KTOP=ktop, KP=triton.next_power_of_2(ktop), BD=bd, num_warps=4
    )
    return y
