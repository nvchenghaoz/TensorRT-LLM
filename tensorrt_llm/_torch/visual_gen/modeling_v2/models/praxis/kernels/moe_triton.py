"""Triton BF16 routed-expert MoE for praxis.moe_experts (SM120: mma.sync, cp.async pipelines).

  align    counts per expert (int32 histogram) and each pick's row in the expert-sorted, BLOCK_M-padded
           order; no host sync. A pick's row inside its expert does not change its numbers (every GEMM
           row is computed independently, in the same K order), so the atomic slot order is harmless:
           outputs are bitwise reproducible.
  fc1      grouped GEMM with the A rows gathered from the tokens (no expand pass); the N-tile computes
           up rows [n, n+BN) and gate rows [H+n, H+n+BN) of fc1 [E, 2H, C], so SwiGLU runs in the
           epilogue with the reference's rounding: up, gate -> bf16; act = bf16(silu(f32 gate) * f32 up)
  fc2      grouped GEMM over act [rows, H] x fc2 [E, C, H]; epilogue bf16(acc_f32 * w_f32) scattered to
           the pick's slot [T * top_k, C]
  finalize sum of the top_k slots in pick order in fp32 -> bf16; optionally + a bf16 residual (the shared
           expert) rounded as torch's bf16 add: bf16(f32(a) + f32(b))
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .launch import FastKernel


@triton.jit
def _expert_of_block(counts_ptr, row0, E: tl.constexpr, BLOCK_M: tl.constexpr):
    """(expert, start row of the expert, its pick count, total padded rows) for the block at row0."""
    e = tl.arange(0, E)
    cnt = tl.load(counts_ptr + e)
    pad = (cnt + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    pad_end = tl.cumsum(pad, 0)
    total = tl.sum(pad, 0)
    expert = tl.sum((pad_end <= row0).to(tl.int32), 0)
    e_start = tl.sum(tl.where(e < expert, pad, 0), 0)
    e_cnt = tl.sum(tl.where(e == expert, cnt, 0), 0)
    return expert, e_start, e_cnt, total


@triton.jit
def _hist_kernel(ids_ptr, counts_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    ids = tl.load(ids_ptr + offs, mask=m, other=0)
    tl.atomic_add(counts_ptr + ids, tl.full([BLOCK], 1, tl.int32), mask=m, sem="relaxed")


@triton.jit
def _scatter_kernel(ids_ptr, counts_ptr, cursor_ptr, sorted_ptr, N, E: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    ids = tl.load(ids_ptr + offs, mask=m, other=0)
    pos = tl.atomic_add(cursor_ptr + ids, tl.full([BLOCK], 1, tl.int32), mask=m, sem="relaxed")
    start = tl.load(counts_ptr + E + ids, mask=m, other=0)   # padded start of the expert (_pad_start_kernel)
    tl.store(sorted_ptr + start + pos, offs, mask=m)


@triton.jit
def _pad_start_kernel(counts_ptr, E: tl.constexpr, BLOCK_M: tl.constexpr):
    e = tl.arange(0, E)
    cnt = tl.load(counts_ptr + e)
    pad = (cnt + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    tl.store(counts_ptr + E + e, tl.cumsum(pad, 0) - pad)


@triton.jit
def _swizzle(pid, num_m, num_n, GROUP_M: tl.constexpr):
    width = GROUP_M * num_n
    group = pid // width
    first_m = group * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % gsize
    pid_n = (pid % width) // gsize
    return pid_m, pid_n


@triton.jit
def _fc1_swiglu_kernel(x_ptr, w1_ptr, act_ptr, sorted_ptr, counts_ptr, num_m,
                       stride_x, stride_we, stride_wn, stride_act,
                       E: tl.constexpr, TOPK: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                       GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_n: tl.constexpr = H // BLOCK_N
    pid_m, pid_n = _swizzle(pid, num_m, num_n, GROUP_M)
    row0 = pid_m * BLOCK_M
    expert, e_start, e_cnt, total = _expert_of_block(counts_ptr, row0, E, BLOCK_M)
    if row0 >= total:
        return
    offs_m = row0 + tl.arange(0, BLOCK_M)
    valid = (offs_m - e_start) < e_cnt
    pick = tl.load(sorted_ptr + offs_m, mask=valid, other=0)
    tok = (pick // TOPK).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    a_ptrs = x_ptr + tok[:, None] * stride_x + offs_k[None, :]
    wb = w1_ptr + expert.to(tl.int64) * stride_we
    bu_ptrs = wb + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None]
    bg_ptrs = bu_ptrs + H * stride_wn
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        bu = tl.load(bu_ptrs)
        bg = tl.load(bg_ptrs)
        acc_u = tl.dot(a, bu, acc_u)
        acc_g = tl.dot(a, bg, acc_g)
        a_ptrs += BLOCK_K
        bu_ptrs += BLOCK_K
        bg_ptrs += BLOCK_K
    up = acc_u.to(tl.bfloat16).to(tl.float32)
    gate = acc_g.to(tl.bfloat16).to(tl.float32)
    silu = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate))   # torch's silu: x / (1 + exp(-x))
    act = (silu * up).to(tl.bfloat16)
    out_ptrs = act_ptr + offs_m[:, None].to(tl.int64) * stride_act + offs_n[None, :]
    tl.store(out_ptrs, act, mask=valid[:, None])


@triton.jit
def _fc2_kernel(act_ptr, w2_ptr, picks_ptr, wts_ptr, sorted_ptr, counts_ptr, num_m,
                stride_act, stride_we, stride_wn, stride_p,
                E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_n: tl.constexpr = N // BLOCK_N
    pid_m, pid_n = _swizzle(pid, num_m, num_n, GROUP_M)
    row0 = pid_m * BLOCK_M
    expert, e_start, e_cnt, total = _expert_of_block(counts_ptr, row0, E, BLOCK_M)
    if row0 >= total:
        return
    offs_m = row0 + tl.arange(0, BLOCK_M)
    valid = (offs_m - e_start) < e_cnt
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    a_ptrs = act_ptr + offs_m[:, None].to(tl.int64) * stride_act + offs_k[None, :]
    b_ptrs = w2_ptr + expert.to(tl.int64) * stride_we + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    pick = tl.load(sorted_ptr + offs_m, mask=valid, other=0)
    w = tl.load(wts_ptr + pick, mask=valid, other=0.0)
    out = (acc * w[:, None]).to(tl.bfloat16)
    out_ptrs = picks_ptr + pick[:, None].to(tl.int64) * stride_p + offs_n[None, :]
    tl.store(out_ptrs, out, mask=valid[:, None])


@triton.jit
def _finalize_kernel(picks_ptr, res_ptr, skip_ptr, out_ptr, T, C: tl.constexpr, TOPK: tl.constexpr,
                     HAS_RES: tl.constexpr, HAS_SKIP: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = (offs_t < T)[:, None]
    base = offs_t[:, None].to(tl.int64) * (TOPK * C) + offs_c[None, :]
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        acc += tl.load(picks_ptr + base + k * C, mask=m, other=0.0).to(tl.float32)
    out = acc.to(tl.bfloat16)
    o = offs_t[:, None].to(tl.int64) * C + offs_c[None, :]
    if HAS_RES:
        out = (out.to(tl.float32) + tl.load(res_ptr + o, mask=m, other=0.0).to(tl.float32)).to(tl.bfloat16)
    if HAS_SKIP:   # the block's residual add, a third eager bf16 add: bf16(f32(skip) + f32(out))
        out = (tl.load(skip_ptr + o, mask=m, other=0.0).to(tl.float32) + out.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + o, out, mask=m)


# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages) per GEMM, by T upper bound. Measured on
# RTX PRO 6000 (SM120) at the served T with the captured routing (experiments/czeo/moe2, sweep jobs 26,
# 31, 44, 49): BLOCK_M 64 up to the first call's decoder (T 4372), 128 at the later decoder (T 8740).
# The batched-guidance T (one call over the guided + unguided passes: first call encoder 2567 /
# decoder 8744, later call 6935 / 17480) have their own buckets (experiments/czeo/moe29, sweep jobs
# 464, 467, 529, 530): GROUP_M 64 (expert-major tile order) and an fc2 N tile of 256. The per-pass T
# (1279 / 1288, 3463 / 3472, 4372, 8740) keep their entries. Every config runs the same k16 MMA chain
# over K (no split-K) with the same epilogues, so the output does not depend on the config: bitwise.
DEFAULT_CONFIGS = {
    "fc1": [(2047, (64, 128, 64, 16, 8, 3)), (3071, (64, 128, 64, 64, 8, 3)), (6144, (64, 128, 64, 16, 8, 3)),
            (8191, (128, 64, 32, 64, 4, 4)), (8740, (128, 64, 32, 16, 4, 4)), (12287, (128, 64, 32, 64, 4, 4)),
            (1 << 30, (128, 64, 32, 64, 4, 3))],
    "fc2": [(2047, (64, 128, 64, 16, 4, 3)), (3071, (64, 128, 64, 64, 8, 3)), (6144, (64, 128, 64, 16, 4, 3)),
            (8191, (128, 256, 64, 32, 8, 3)), (8740, (128, 128, 32, 16, 4, 4)), (12287, (128, 256, 64, 32, 8, 3)),
            (1 << 30, (128, 256, 64, 8, 8, 3))],
}


def pick_config(kind: str, T: int, configs=None):
    for bound, cfg in (configs or DEFAULT_CONFIGS)[kind]:
        if T <= bound:
            return cfg
    raise AssertionError


# The align and finalize kernels launch through FastKernel (kernels/launch.py: the JIT's CompiledKernel
# cached per specialization, launched directly; the same binaries as the JIT launch, so bitwise equal,
# with ~6-12 us less host time per launch). Launch options as the JIT calls had them (Triton's defaults
# for the align kernels, num_warps=4 for finalize).
_HIST = FastKernel(_hist_kernel, "pp i")
_PAD_START = FastKernel(_pad_start_kernel, "p")
_SCATTER = FastKernel(_scatter_kernel, "pppp i")
_FINALIZE = FastKernel(_finalize_kernel, "pppp i", num_warps=4)


def align(flat_ids: Tensor, num_experts: int, block_m: int):
    """counts [2E] int32 (counts, then padded starts) and sorted [N + E * block_m] int32 pick ids."""
    N = flat_ids.numel()
    counts = torch.zeros(2 * num_experts + num_experts, dtype=torch.int32, device=flat_ids.device)
    cursor = counts[2 * num_experts:]
    BLOCK = 1024
    nb = (N + BLOCK - 1) // BLOCK
    E, bm = int(num_experts), int(block_m)
    _HIST((nb,), (flat_ids, counts, N), (BLOCK,))
    _PAD_START((1,), (counts,), (E, bm))
    sorted_ids = torch.empty(N + num_experts * block_m, dtype=torch.int32, device=flat_ids.device)
    _SCATTER((nb,), (flat_ids, counts, cursor, sorted_ids, N), (E, BLOCK))
    return counts, sorted_ids


Tensor = torch.Tensor


def fc1_swiglu(tokens: Tensor, counts: Tensor, sorted_ids: Tensor, fc1: Tensor, top_k: int, cfg) -> Tensor:
    BM, BN, BK, GM, nw, ns = cfg
    E, two_h, C = fc1.shape
    H = two_h // 2
    rows = sorted_ids.numel()
    num_m = triton.cdiv(rows, BM)
    act = torch.empty(num_m * BM, H, dtype=tokens.dtype, device=tokens.device)
    _fc1_swiglu_kernel[(num_m * (H // BN),)](
        tokens, fc1, act, sorted_ids, counts, num_m, tokens.stride(0), fc1.stride(0), fc1.stride(1), act.stride(0),
        E=E, TOPK=top_k, K=C, H=H, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM, num_warps=nw, num_stages=ns)
    return act


def fc2_scatter(act: Tensor, counts: Tensor, sorted_ids: Tensor, weights: Tensor, fc2: Tensor, num_picks: int,
                cfg) -> Tensor:
    BM, BN, BK, GM, nw, ns = cfg
    E, C, H = fc2.shape
    num_m = triton.cdiv(sorted_ids.numel(), BM)
    picks = torch.empty(num_picks, C, dtype=act.dtype, device=act.device)
    _fc2_kernel[(num_m * (C // BN),)](
        act, fc2, picks, weights, sorted_ids, counts, num_m, act.stride(0), fc2.stride(0), fc2.stride(1),
        picks.stride(0), E=E, K=H, N=C, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=GM, num_warps=nw, num_stages=ns)
    return picks


def finalize(picks: Tensor, T: int, top_k: int, residual: Tensor | None = None, skip: Tensor | None = None) -> Tensor:
    C = picks.shape[-1]
    out = torch.empty(T, C, dtype=picks.dtype, device=picks.device)
    BT, BC = 8, 256
    T, C, top_k = int(T), int(C), int(top_k)
    _FINALIZE(((T + BT - 1) // BT, C // BC),
              (picks, residual if residual is not None else out, skip if skip is not None else out, out, T),
              (C, top_k, residual is not None, skip is not None, BT, BC))
    return out


def moe_experts(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                residual: Tensor | None = None, configs=None, skip: Tensor | None = None) -> Tensor:
    """[T, C] bf16: the routed experts' weighted sum (+ residual when given, then + skip when given: the
    block's residual stream, an eager bf16 add each), the reference's math."""
    T, top_k = topk_ids.shape
    E = fc1.shape[0]
    tokens = tokens.contiguous()
    cfg1, cfg2 = pick_config("fc1", T, configs), pick_config("fc2", T, configs)
    if cfg1[0] != cfg2[0]:
        raise ValueError("fc1 and fc2 share the aligned order: their BLOCK_M must match")
    flat = topk_ids.reshape(-1).to(torch.int32)
    counts, sorted_ids = align(flat, E, cfg1[0])
    act = fc1_swiglu(tokens, counts, sorted_ids, fc1, top_k, cfg1)
    picks = fc2_scatter(act, counts, sorted_ids, topk_weights.reshape(-1).float().contiguous(), fc2, T * top_k, cfg2)
    return finalize(picks, T, top_k, None if residual is None else residual.contiguous(),
                    None if skip is None else skip.contiguous())
