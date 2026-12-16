"""Fused rotary + weightless RMS norm of the action expert's q and k (op praxis.expert_qk_rope_norm).

One launch covers q's and k's heads (each with its own token count and rotary table). Per row of D = 64:
rotate in float32 with apply_rope's op order (channel j pairs with j + 32; a = x0 * cos - x1 * sin,
b = x1 * cos + x0 * sin; compiled without FMA contraction, as torch's eager kernels round every product),
round to bf16 (apply_rope's .to), square in bf16 (torch's bf16 x ** 2: float32 product, one rounding),
sum the squares in float32 in the order of torch's mean reduction over a contiguous 64-wide row (32 lanes
each sum elements t and t + 32, then a shuffle-down tree with offsets 16, 8, 4, 2, 1; matched bitwise on
CUDA, jobs 176 / 180), times 1 / 64, plus
eps, rsqrt (libdevice), times the float32 row, rounded to bf16. Writes [1, H, N, D] contiguous.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .launch import FastKernel


@triton.jit
def _half_fold(s, BN: tl.constexpr, W: tl.constexpr):
    # s [BN, W]: lane i + lane i + W / 2 (one step of a shuffle-down tree with halving offsets)
    lo, hi = tl.split(tl.permute(tl.reshape(s, [BN, 2, W // 2]), (0, 2, 1)))
    return lo + hi


@triton.jit
def _row(x_ptr, x_sn, t_ptr, t_sn, o_ptr, n, blk, eps,
         D: tl.constexpr, BN: tl.constexpr, SUM_MODE: tl.constexpr):
    HALF: tl.constexpr = D // 2
    rows = blk * BN + tl.arange(0, BN)
    cols = tl.arange(0, HALF)
    m2 = (rows < n)[:, None]
    rows64 = rows.to(tl.int64)
    xp = x_ptr + rows64[:, None] * x_sn + cols[None, :]
    x0 = tl.load(xp, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(xp + HALF, mask=m2, other=0.0).to(tl.float32)
    tp = t_ptr + rows64[:, None] * t_sn + cols[None, :] * 2
    cos = tl.load(tp, mask=m2, other=1.0)
    sin = tl.load(tp + 1, mask=m2, other=0.0)
    a = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    b = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    qa = (a * a).to(tl.bfloat16).to(tl.float32)
    qb = (b * b).to(tl.bfloat16).to(tl.float32)
    if SUM_MODE == 0:
        s = qa + qb                       # lane t of 32: element t + element t + 32
        s = _half_fold(s, BN, HALF)       # offset 16
        s = _half_fold(s, BN, HALF // 2)  # offset 8
        s = _half_fold(s, BN, HALF // 4)  # offset 4
        s = _half_fold(s, BN, HALF // 8)  # offset 2
        s = _half_fold(s, BN, HALF // 16)  # offset 1
        ss = tl.reshape(s, [BN])
    else:
        ss = tl.sum(qa + qb, axis=1)
    rstd = libdevice.rsqrt(ss * (1.0 / D) + eps)
    r2 = rstd[:, None]
    op = o_ptr + rows64[:, None] * D + cols[None, :]
    tl.store(op, (a * r2).to(tl.bfloat16), mask=m2)
    tl.store(op + HALF, (b * r2).to(tl.bfloat16), mask=m2)


@triton.jit
def _expert_qk_rope_norm_kernel(
    q_ptr, k_ptr, qt_ptr, kt_ptr, qo_ptr, ko_ptr,
    NQ, NK, NBQ, NBK, H, eps,
    q_sn, k_sn, qt_sn, kt_sn,
    D: tl.constexpr, BN: tl.constexpr, SUM_MODE: tl.constexpr,
):
    # programs [0, H * NBQ) cover q (head-major), the rest cover k
    pid = tl.program_id(0)
    if pid < H * NBQ:
        h = pid // NBQ
        blk = pid % NBQ
        _row(q_ptr + h * D, q_sn, qt_ptr, qt_sn, qo_ptr + h.to(tl.int64) * NQ * D, NQ, blk, eps,
             D, BN, SUM_MODE)
    else:
        p = pid - H * NBQ
        h = p // NBK
        blk = p % NBK
        _row(k_ptr + h * D, k_sn, kt_ptr, kt_sn, ko_ptr + h.to(tl.int64) * NK * D, NK, blk, eps,
             D, BN, SUM_MODE)


_EXPERT_QK: dict[int, FastKernel] = {}   # per num_warps


def expert_qk_rope_norm(q: torch.Tensor, k: torch.Tensor, q_table: torch.Tensor, k_table: torch.Tensor,
                        num_heads: int, head_dim: int, eps: float, *, block_n: int = 32,
                        num_warps: int = 4, sum_mode: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """q [1, NQ, H * D], k [1, NK, H * D] bf16 (unit channel stride), tables [1, N, D / 2, 2] float32
    -> (q [1, H, NQ, D], k [1, H, NK, D]) bf16, rotated and normalized."""
    nq, nk = q.shape[1], k.shape[1]
    D, H = head_dim, num_heads
    qo = torch.empty(1, H, nq, D, device=q.device, dtype=q.dtype)
    ko = torch.empty(1, H, nk, D, device=k.device, dtype=k.dtype)
    nbq, nbk = triton.cdiv(nq, block_n), triton.cdiv(nk, block_n)
    fk = _EXPERT_QK.get(num_warps)
    if fk is None:
        fk = _EXPERT_QK[num_warps] = FastKernel(_expert_qk_rope_norm_kernel, "pppppp iiiii f iiii",
                                                 num_warps=num_warps, enable_fp_fusion=False)
    fk((H * (nbq + nbk),),
       (q, k, q_table, k_table, qo, ko, nq, nk, nbq, nbk, H, eps,
        q.stride(1), k.stride(1), q_table.stride(1), k_table.stride(1)),
       (D, block_n, sum_mode))
    return qo, ko


def supported(q: torch.Tensor, k: torch.Tensor, q_table: torch.Tensor, k_table: torch.Tensor,
              num_heads: int, head_dim: int) -> bool:
    """The layouts the kernel reads: batch 1, bf16, unit channel stride, D = 64, float32 tables of
    [1, N, D / 2, 2] with unit pair stride 2."""
    return (q.is_cuda and q.dim() == 3 and k.dim() == 3 and q.shape[0] == 1 and k.shape[0] == 1
            and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and head_dim == 64
            and q.shape[2] == num_heads * head_dim and k.shape[2] == num_heads * head_dim
            and q.stride(2) == 1 and k.stride(2) == 1
            and all(t.dtype == torch.float32 and t.dim() == 4 and t.shape[0] == 1 and t.shape[2] == head_dim // 2
                    and t.stride(3) == 1 and t.stride(2) == 2 for t in (q_table, k_table))
            and q_table.shape[1] == q.shape[1] and k_table.shape[1] == k.shape[1])
