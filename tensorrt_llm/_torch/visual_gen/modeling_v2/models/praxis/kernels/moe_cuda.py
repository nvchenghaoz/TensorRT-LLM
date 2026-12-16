"""CUDA grouped GEMMs for praxis.moe_experts (csrc/moe_gemm.cu): the fc1 + SwiGLU and fc2 +
pick-weight kernels of kernels/moe_triton.py as hand-written SM120 mma.sync GEMMs (cp.async multistage,
ldmatrix, k16 steps in ascending K with the fp32 accumulator carried, no split-K, the same epilogue
rounding), so every output is bitwise equal to main's Triton kernels. Mixed-M tiles: each expert's rows,
padded to `pad` (32), run as 128-row tiles plus one 32 / 64 / 96-row tail tile. align (with block_m = pad)
and finalize are main's. Built once per machine with load_extension, without -use_fast_math (accurate
expf, IEEE division).
"""
from __future__ import annotations

from pathlib import Path

import torch
import triton

from ..runtime import settings
from ..runtime import pdl
from ..runtime.extension import load_extension

from . import moe_enc, moe_triton

Tensor = torch.Tensor
_ROOT = Path(__file__).resolve().parents[1]   # the praxis target
TILE_M = 128
PAD = 32


CUDA_FLAGS = ("-O3",)   # no -use_fast_math (coach note 1202): accurate expf, IEEE division
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_extension("praxis_moe_gemm", ["csrc/moe_gemm.cu"], _ROOT, cuda_flags=CUDA_FLAGS)
        print(f"praxis_moe_gemm: built/loaded with extra_cuda_cflags {list(CUDA_FLAGS)}", flush=True)
    return _EXT


def order_threshold(num_tokens: int) -> int:
    """The tile order's split (moe_gemm.cu order_kernel): experts with more padded rows than this form the
    compute-heavy stream, merged in proportion with the others (single-tile experts, which mostly stream
    weights). One value at every served T: measured on the captured skewed routing (experiments/czeo/moe79/
    sweep.py, jobs 1232 / 1233) faster than expert index order at every served T (1279 ... 17480; most at
    the encoder T 2567 / 3464 / 4743 / 6935), neutral on uniform routing (job 1236). Any value gives the
    same bits (the order only picks which CTA computes a tile)."""
    return 128


def prepare(topk_ids: Tensor, num_experts: int, pad: int = PAD):
    """(counts, sorted_ids, tinfo, num_m): main's align at block_m = pad plus the tile table (each tile
    position's expert and local tile, in the scheduler's order)."""
    flat = topk_ids.reshape(-1).to(torch.int32)
    counts, sorted_ids = moe_triton.align(flat, num_experts, pad)
    num_m = triton.cdiv(flat.numel(), TILE_M) + num_experts
    tinfo = torch.empty(num_m, dtype=torch.int32, device=flat.device)
    ext().order(counts, tinfo, num_experts, pad, num_m, order_threshold(topk_ids.shape[0]))
    return counts, sorted_ids, tinfo, num_m


# L2 policy bits (csrc/moe_gemm.cu L2_*): cache hints, CTA order and discarding dead lines only, so every
# output is bitwise the same whatever the bits. Stage 0 (experiments/czeo/moe_l2/stage0.py, jobs 1601 / 1615 /
# 1643): evict_first weights (a) +3-5 % slower; reverse fc2 order (b) and 256 B prefetch neutral; discard (d)
# and evict_last act / slot stores (c) + evict_last x gathers (e) win: fc1 20 / fc2 12 is 33-78 us per
# layer-step faster at T 2188-17480 (fused) and 52-76 us at T 1092 against main's split path there.
L2_B_EF, L2_REV, L2_ST_EL, L2_DISCARD, L2_A_EL, L2_PF256 = 1, 2, 4, 8, 16, 32


def l2_policy(T: int) -> tuple[int, int]:
    """(fc1 bits, fc2 bits) of the L2 policy at T (csrc/moe_gemm.cu L2_*), from settings.PRAXIS_MOE_L2_POLICY:
    the first (lo, hi, fc1, fc2) row with lo <= T <= hi; (0, 0), main's kernels, when none matches."""
    for lo, hi, p1, p2 in settings.PRAXIS_MOE_L2_POLICY:
        if lo <= T <= hi:
            return int(p1), int(p2)
    return 0, 0


def fc1_swiglu(tokens: Tensor, prep, fc1: Tensor, top_k: int, pad: int = PAD, group_m: int = 16,
               pol: int = 0, mod=None) -> Tensor:
    counts, sorted_ids, tinfo, num_m = prep
    act = torch.empty(sorted_ids.numel(), fc1.shape[1] // 2, dtype=tokens.dtype, device=tokens.device)
    (mod or ext()).fc1_swiglu(tokens, fc1, act, sorted_ids, counts, tinfo, top_k, pad, num_m, group_m, pol)
    return act


def fc2_scatter(act: Tensor, prep, weights: Tensor, fc2: Tensor, num_picks: int, pad: int = PAD,
                group_m: int = 16, pol: int = 0, mod=None) -> Tensor:
    counts, sorted_ids, tinfo, num_m = prep
    picks = torch.empty(num_picks, fc2.shape[1], dtype=act.dtype, device=act.device)
    (mod or ext()).fc2_scatter(act, fc2, picks, weights, sorted_ids, counts, tinfo, pad, num_m, group_m, pol)
    return picks


def fc2_finalize(act: Tensor, prep, weights: Tensor, fc2: Tensor, T: int, top_k: int,
                 residual: Tensor | None, skip: Tensor | None, pad: int = PAD, group_m: int = 16,
                 mod=None, pol: int = 0, picks: Tensor | None = None) -> Tensor:
    """fc2 + pick weight with main's finalize fused by last arrival (MODE 2 of moe_gemm.cu): [T, C] bf16,
    bitwise fc2_scatter + moe_triton.finalize. The arrival counters are a fresh zeroed buffer per call.
    `picks` (tests: e.g. NaN-prefilled) replaces the fresh slot buffer; under the L2_DISCARD bit its contents
    are undefined after the call (the slot lines are discarded once summed)."""
    counts, sorted_ids, tstart, num_m = prep
    C = fc2.shape[1]
    if picks is None:
        picks = torch.empty(T * top_k, C, dtype=act.dtype, device=act.device)
    out = torch.empty(T, C, dtype=act.dtype, device=act.device)
    arrive = torch.zeros(T * (C // 256), dtype=torch.int32, device=act.device)
    (mod or ext()).fc2_finalize(act, fc2, picks, weights, sorted_ids, counts, tstart, arrive,
                       out if residual is None else residual, out if skip is None else skip, out,
                       residual is not None, skip is not None, pad, num_m, group_m, pol)
    fc2_finalize.last_arrive = arrive   # tests: every counter reaches top_k
    return out


# T ranges (inclusive) where the fused fc2 + finalize is used. Stage 0 (experiments/czeo/moe83/stage0.py,
# jobs 1210 / 1225, per layer fc2 + finalize): fused saves 58-63 us at T 6935, 111-122 at 8744, 219-226 at
# 17480 (skewed routing), 9-22 at 2184-3464, 30-41 at 4372-4743; at T 1279 it ties (-0.6 / +1.2 us), so the
# separate finalize pass stays below 2048. Both paths are bitwise equal.
FUSED_T = ((2048, 1 << 30),)


def use_fused(T: int) -> bool:
    return any(lo <= T <= hi for lo, hi in FUSED_T)


JOINS = ("fc2", "fc1")


def fc2_early(T: int) -> str | None:
    """The join mode ("fc2" / "fc1") when fc2 runs PDL-launched behind an EARLY fc1 at T (settings.
    PRAXIS_MOE_FC2_EARLY, the first (lo, hi, join) row with lo <= T <= hi, and kernels/pdl.enabled("moe_fc2")),
    else None: main's launches. Host-only."""
    if not settings.PRAXIS_MOE_FC2_EARLY or not pdl.enabled("moe_fc2"):
        return None
    for lo, hi, join in settings.PRAXIS_MOE_FC2_EARLY:
        if lo <= T <= hi:
            if join not in JOINS:
                raise ValueError(f"PRAXIS_MOE_FC2_EARLY join {join!r} not in {JOINS}")
            return join
    return None


def _moe_experts_early(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, fused, residual_ready, prep, enc,
                       p1, p2, pad, group_m, join):
    """moe_experts with fc2 PDL-launched behind an EARLY fc1 (csrc/moe_gemm.cu EARLY): the same kernels' math
    and the same outputs, bitwise. Every buffer fc2 writes (slots, out), the fused path's zeroed arrivals
    (T * C / 256) and the zeroed ready counters (num_m) are allocated before fc1, so no kernel runs between fc1
    and fc2 but the optional join wait; fc1's inputs (tokens, banks, prep) stay referenced here past the fc2
    launch (kernels/pdl.py R1's WAR case)."""
    T, top_k = topk_ids.shape
    counts, sorted_ids, tinfo, num_m = prep
    C, H = fc2.shape[1], fc1.shape[1] // 2
    weights = topk_weights.reshape(-1).float().contiguous()
    residual = None if residual is None else residual.contiguous()
    skip = None if skip is None else skip.contiguous()
    fused = fused and top_k == 8
    # main's buffers in main's allocation order and sizes (act, slots, out, arrive), so the caching allocator
    # hands out the same blocks as main's launches; then the small ready counters
    act = torch.empty(sorted_ids.numel(), H, dtype=tokens.dtype, device=tokens.device)
    picks = torch.empty(T * top_k, C, dtype=tokens.dtype, device=tokens.device)
    out = torch.empty(T, C, dtype=tokens.dtype, device=tokens.device) if fused else None
    arrive = torch.zeros(T * (C // 256), dtype=torch.int32, device=tokens.device) if fused else None
    ready = torch.zeros(num_m, dtype=torch.int32, device=tokens.device)
    stream = torch.cuda.current_stream(tokens.device)
    if residual_ready is not None and join == "fc1":
        stream.wait_event(residual_ready)
    if enc is None:
        ext().fc1_swiglu_early(tokens, fc1, act, sorted_ids, counts, tinfo, ready, top_k, pad, num_m, group_m, p1)
    else:
        moe_enc.ext().fc1_swiglu_enc_early(tokens, enc.enc, act, sorted_ids, counts, tinfo, ready, enc.E, enc.H,
                                           enc.base, top_k, pad, num_m, group_m, moe_enc.l2_hint(T))
    moe_experts.last_ready = ready   # tests: every live tile's counter reaches fc1's num_n
    if fused:
        if residual_ready is not None and join == "fc2":
            stream.wait_event(residual_ready)
        ext().fc2_finalize_early(act, fc2, picks, weights, sorted_ids, counts, tinfo, arrive, ready,
                                 out if residual is None else residual, out if skip is None else skip, out,
                                 residual is not None, skip is not None, pad, num_m, group_m, p2)
        fc2_finalize.last_arrive = arrive
        return out
    ext().fc2_scatter_early(act, fc2, picks, weights, sorted_ids, counts, tinfo, ready, pad, num_m, group_m, p2)
    if residual_ready is not None and join == "fc2":
        stream.wait_event(residual_ready)
    return moe_triton.finalize(picks, T, top_k, residual, skip)


def moe_experts(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                residual: Tensor | None = None, pad: int = PAD, group_m: int = 16,
                skip: Tensor | None = None, fused: bool | None = None,
                residual_ready: torch.cuda.Event | None = None,
                pol: tuple[int, int] | None = None, early: str | None | bool = True) -> Tensor:
    """[T, C] bf16: the routed experts' weighted sum (+ residual, then + skip, each the eager bf16 add in
    main's Triton finalize), bitwise main's moe_triton.moe_experts. `fused` (default: the FUSED_T table)
    sums the picks in fc2's epilogue by last arrival instead of a separate finalize pass.
    `residual_ready` (scheduling only): an event that `residual` is written behind (e.g. the shared expert
    on a side stream); the launching stream waits on it just before the first kernel that reads residual
    (fc2_finalize, or the finalize), so prepare and fc1 run beside the residual's producer. `pol` (default:
    l2_policy(T), the PRAXIS_MOE_L2_POLICY table) is the (fc1, fc2) L2 policy bits: the same outputs; the
    fc1 bits apply to the bf16 fc1 kernel only (the encoded fc1 takes moe_enc.l2_hint(T), PRAXIS_MOE_ENC_L2).
    `early` (scheduling only, the same outputs): True (default) the PRAXIS_MOE_FC2_EARLY table (fc2_early),
    False main's launches, "fc2" / "fc1" that join mode forced (tests)."""
    T, top_k = topk_ids.shape
    p1, p2 = l2_policy(T) if pol is None else pol
    tokens = tokens.contiguous()
    prep = prepare(topk_ids, fc1.shape[0], pad)
    enc = moe_enc.lookup(fc1, T)   # the proven 12-bit copy of fc1 (PRAXIS_MOE_ENCODED_BANKS), or None
    join = fc2_early(T) if early is True else (early or None)
    if join is not None and fc2.shape[2] % 128 == 0:
        if fused is None:
            fused = use_fused(T) or bool(p2 & L2_DISCARD)
        return _moe_experts_early(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, fused, residual_ready,
                                  prep, enc, p1, p2, pad, group_m, join)
    act = (fc1_swiglu(tokens, prep, fc1, top_k, pad, group_m, pol=p1) if enc is None
           else moe_enc.fc1_swiglu(tokens, prep, enc, top_k, pad, group_m, hint=moe_enc.l2_hint(T)))
    weights = topk_weights.reshape(-1).float().contiguous()
    residual = None if residual is None else residual.contiguous()
    skip = None if skip is None else skip.contiguous()
    if fused is None:
        # the discard bit lives in the fused path (MODE 2); bits 0 keep main's FUSED_T
        fused = use_fused(T) or bool(p2 & L2_DISCARD)
    if fused and top_k == 8:
        if residual_ready is not None:
            torch.cuda.current_stream(tokens.device).wait_event(residual_ready)
        return fc2_finalize(act, prep, weights, fc2, T, top_k, residual, skip, pad, group_m, pol=p2)
    picks = fc2_scatter(act, prep, weights, fc2, T * top_k, pad, group_m, pol=p2)
    if residual_ready is not None:
        torch.cuda.current_stream(tokens.device).wait_event(residual_ready)
    return moe_triton.finalize(picks, T, top_k, residual, skip)
