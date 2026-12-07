# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert at 1..8 rows: three small PDL-chained Triton launches on the piece's FP8
weights with per-row 1x128 power-of-two scales (the layout ``moe_weights.load_shared_expert`` prepares).

Port of the decode shared-expert MLP of this model's earlier sm_120 implementation (cz-inference-engine's low-M FP8
block-scale MLP). Changed for this target's weight layout: the weight scales are per row and 128 columns (the
earlier one read 128x128 blocks), and every rank runs its whole zero-padded piece (the earlier one split a shared
1152-column shard between two ranks by a device-side 128-block range).

Math (the engine's SM120 FP8 block-scale shared-expert chain, in another summation order):
* x is quantized per token and 128-column group as per_token_quant_and_transform does (UE8M0 scale =
  2^ceil(log2(amax/448)));
* gate/up: per 128-K block an fp32 tensor-core sum of exact e4m3 x e4m3 products, times the two power-of-two scales
  (exact), summed over blocks in fp32 and rounded to bf16 like the GEMM output;
* SwiGLU as silu_and_mul (gate upper clamp, symmetric up clamp), rounded to bf16; then the same per-token 1x128
  requantization;
* down: per 128-K block, an fp32 tensor-core sum of exact e4m3 x e4m3 products, scaled by both scales, summed in
  fp32 and rounded to bf16.

Tokens are the MMA N dimension (padded to 16), so one compiled variant serves M = 1..16. Small CTAs (no large
shared-memory footprint) so they co-reside with the routed experts' persistent kernel on the main stream.
"""

import torch
import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]

MAX_TOKENS = 8
_TM = 16  # token tile (MMA N), >= MAX_TOKENS

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_MIN = -_FP8_MAX

# Launch configuration.
_GU_BN = 16
_GU_SUB = 2
_GU_WARPS = 4
_GU_STAGES = 3
_DN_BN = 64
_DN_WARPS = 4
_DN_STAGES = 2


@triton.jit
def _quant_rows_128(v, fp8_max, fp8_min):
    """v: [R, 128] fp32. Returns the e4m3 values and the UE8M0 scale per row, as
    _per_token_quant_and_transform_kernel computes them."""
    amax = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-10)
    s = amax / fp8_max
    s = tl.exp2(tl.ceil(tl.log2(tl.abs(s))))
    q = tl.clamp(v / s[:, None], fp8_min, fp8_max).to(tl.float8e4nv)
    return q, s


@triton.jit(do_not_specialize=["M"])
def _xq_kernel(
    x_ptr,
    xq_ptr,
    xs_ptr,
    M,
    stride_xm,
    fp8_max,
    fp8_min,
    K: tl.constexpr,
    TM: tl.constexpr,
):
    """x [M, K] bf16 -> e4m3 xq [TM, K] (rows >= M zero) and fp32 xs [TM, K/128], per token and 128-column group as
    per_token_quant_and_transform."""
    kb = tl.program_id(0)
    tl.extra.cuda.gdc_launch_dependents()
    offs_m = tl.arange(0, TM)
    offs_k = tl.arange(0, 128)
    msk = offs_m[:, None] < M
    v = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + kb * 128 + offs_k[None, :], mask=msk, other=0.0
    ).to(tl.float32)
    q, s = _quant_rows_128(v, fp8_max, fp8_min)
    tl.store(xq_ptr + offs_m[:, None] * K + kb * 128 + offs_k[None, :], q)
    tl.store(xs_ptr + offs_m * (K // 128) + kb, s)


@triton.jit(do_not_specialize=["M"])
def _gate_up_kernel(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    g_ptr,
    M,
    stride_wn,
    stride_wsn,
    stride_gm,
    K: tl.constexpr,
    TM: tl.constexpr,
    BN: tl.constexpr,
    SUB: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """g [M, 2P] bf16 = x @ w13^T: one CTA per BN rows of the gate rows then the up rows (w13 [2P, K])."""
    pid = tl.program_id(0)
    tl.extra.cuda.gdc_launch_dependents()
    offs_n = pid * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    offs_m = tl.arange(0, TM)
    w_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn + offs_k[None, :]
    q_ptrs = xq_ptr + offs_m[None, :] * K + offs_k[:, None]  # [128, TM]
    acc = tl.zeros([BN, TM], dtype=tl.float32)
    tl.extra.cuda.gdc_wait()
    for k0 in tl.range(0, K // 128, SUB, num_stages=NUM_STAGES):
        for u in tl.static_range(SUB):
            kb = k0 + u
            w = tl.load(w_ptrs + kb * 128)
            q = tl.load(q_ptrs + kb * 128)
            xs = tl.load(xs_ptr + offs_m * (K // 128) + kb)
            sw = tl.load(ws_ptr + offs_n * stride_wsn + kb)
            p = tl.dot(w, q)
            acc += p * (sw[:, None] * xs[None, :])
    tl.store(
        g_ptr + offs_m[None, :] * stride_gm + offs_n[:, None],
        acc.to(tl.bfloat16),
        mask=offs_m[None, :] < M,
    )


@triton.jit(do_not_specialize=["M"])
def _down_kernel(
    g_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    M,
    stride_gm,
    stride_wn,
    stride_wsn,
    stride_om,
    fp8_max,
    fp8_min,
    INTER: tl.constexpr,
    TM: tl.constexpr,
    BN: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    LIMIT: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """out [M, H] bf16 = requant(swiglu(g)) @ w2^T, SwiGLU + requantization per 128-column block of the piece while
    streaming w2 [H, P]."""
    pid = tl.program_id(0)
    n0 = pid * BN
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    offs_m = tl.arange(0, TM)
    w_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn + offs_k[None, :]
    g_ptrs = g_ptr + offs_m[:, None] * stride_gm + offs_k[None, :]
    gmask = offs_m[:, None] < M
    acc = tl.zeros([BN, TM], dtype=tl.float32)
    tl.extra.cuda.gdc_wait()
    for kb in tl.range(0, INTER // 128, num_stages=NUM_STAGES):
        w = tl.load(w_ptrs + kb * 128)
        a = tl.load(g_ptrs + kb * 128, mask=gmask, other=0.0).to(tl.float32)
        b = tl.load(g_ptrs + INTER + kb * 128, mask=gmask, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            a = tl.minimum(a, LIMIT)
            b = tl.clamp(b, -LIMIT, LIMIT)
        hv = (a * tl.sigmoid(1.0 * a) * (b + 0.0)).to(tl.bfloat16).to(tl.float32)
        q, s = _quant_rows_128(hv, fp8_max, fp8_min)
        sw = tl.load(ws_ptr + offs_n * stride_wsn + kb)
        p = tl.dot(w, tl.trans(q))
        acc += p * (sw[:, None] * s[None, :])
    tl.store(
        out_ptr + offs_m[None, :] * stride_om + offs_n[:, None],
        acc.to(tl.bfloat16),
        mask=offs_m[None, :] < M,
    )


def shared_decode_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    """x [M, H] bf16 (M <= MAX_TOKENS) -> bf16 [M, H]. w13 [2P, H] e4m3 (gate rows then up rows), s13 fp32
    [2P, H/128]; w2 [H, P] e4m3, s2 fp32 [H, P/128] (per-row power-of-two scales). Three launches, PDL-chained."""
    m, k = x.shape
    two_i = w13.shape[0]
    i = two_i // 2
    n = w2.shape[0]
    has_limit = swiglu_limit > 0.0
    xq = torch.empty((_TM, k), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((_TM, k // 128), dtype=torch.float32, device=x.device)
    g = torch.empty((m, two_i), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _xq_kernel[(k // 128,)](x, xq, xs, m, x.stride(0), _FP8_MAX, _FP8_MIN, K=k, TM=_TM, num_warps=4)
    _gate_up_kernel[(two_i // _GU_BN,)](
        xq, xs, w13, s13, g, m, w13.stride(0), s13.stride(0), g.stride(0),
        K=k, TM=_TM, BN=_GU_BN, SUB=_GU_SUB, NUM_STAGES=_GU_STAGES, num_warps=_GU_WARPS, launch_pdl=True,
    )  # fmt: skip
    _down_kernel[(n // _DN_BN,)](
        g, w2, s2, out, m, g.stride(0), w2.stride(0), s2.stride(0), out.stride(0), _FP8_MAX, _FP8_MIN,
        INTER=i, TM=_TM, BN=_DN_BN, HAS_LIMIT=has_limit, LIMIT=float(swiglu_limit) if has_limit else 0.0,
        NUM_STAGES=_DN_STAGES, num_warps=_DN_WARPS, launch_pdl=True,
    )  # fmt: skip
    return out
