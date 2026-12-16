"""Fused activation of the backbone's dense SwiGLU (op `praxis.dense_swiglu`, impl "fused").

The two input GEMMs stay as they are (cuBLAS, the same calls as the reference); the eager
``F.silu(a) * b`` (two launches, a [T, H] bf16 intermediate written and read back: 10 B per element)
becomes one Triton pass over a and b (6 B per element):

  s   = round(x / (1 + expf(-x)))          torch's silu: fp32 opmath, IEEE division, accurate expf
  out = round(float(s) * float(b))         torch's mul: fp32 opmath (bf16 x bf16 is exact in fp32)

expf is libdevice's __nv_expf, the division div_rn, the same rounding points as ops/silu_mul.py
(whose check sweeps all 65536 bf16 gates); bitwise equal to the reference.

A packed [a; b] GEMM (one launch) was measured and rejected: at the first call's encoder N (1279)
it is slower than two GEMMs and it would add 425 MB of derived weights
(experiments/czeo/packed_proj_probe.py).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..runtime import ops

from ..components.layers import dense_swiglu_ref
from .launch import FastKernel

try:
    from triton.language.extra import libdevice as _libdevice
except ImportError:   # older Triton
    from triton.language.extra.cuda import libdevice as _libdevice

BLOCK_T = 4
BLOCK_C = 256     # H = 11520 = 45 column blocks, no masked lanes
NUM_WARPS = 4


@triton.jit
def _silu_mul2_kernel(a_ptr, b_ptr, out_ptr, T, sa, sb, H: tl.constexpr,
                      BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = (tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (rows < T)[:, None] & (cols < H)[None, :]
    g = tl.load(a_ptr + rows[:, None] * sa + cols[None, :], mask=mask, other=0.0)
    u = tl.load(b_ptr + rows[:, None] * sb + cols[None, :], mask=mask, other=0.0)
    x = g.to(tl.float32)
    s = tl.math.div_rn(x, 1.0 + _libdevice.exp(-x)).to(out_ptr.dtype.element_ty)
    y = (s.to(tl.float32) * u.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * H + cols[None, :], y, mask=mask)


_SILU_MUL2: dict[int, FastKernel] = {}   # per num_warps


def silu_mul2(a: Tensor, b: Tensor, *, block_t: int = BLOCK_T, block_c: int = BLOCK_C,
              num_warps: int = NUM_WARPS) -> Tensor:
    """bf16(bf16(silu(a)) * b) of a, b ``[..., H]`` (unit column stride, rows as 2D views) -> contiguous."""
    shape = a.shape
    H = shape[-1]
    a2, b2 = a.reshape(-1, H), b.reshape(-1, H)
    T = a2.shape[0]
    out = torch.empty(shape, dtype=a.dtype, device=a.device)
    if T:
        grid = (triton.cdiv(T, block_t), triton.cdiv(H, block_c))
        fk = _SILU_MUL2.get(num_warps)
        if fk is None:
            fk = _SILU_MUL2[num_warps] = FastKernel(_silu_mul2_kernel, "ppp iii", num_warps=num_warps)
        fk(grid, (a2, b2, out, T, a2.stride(0), b2.stride(0)), (H, block_t, block_c))
    return out


def supported(x: Tensor, a_weight: Tensor, b_weight: Tensor) -> bool:
    return (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and a_weight.dtype == x.dtype
            and b_weight.dtype == x.dtype and a_weight.shape == b_weight.shape)


@ops.implement("praxis.dense_swiglu", "fused")
def dense_swiglu_fused(x: Tensor, a_weight: Tensor, b_weight: Tensor) -> Tensor:
    if not supported(x, a_weight, b_weight):
        return dense_swiglu_ref(x, a_weight, b_weight)
    # praxis.dense_linear is F.linear (its served impl "lt_pinned" bitwise so)
    return silu_mul2(ops.call("praxis.dense_linear", x, a_weight), ops.call("praxis.dense_linear", x, b_weight))


# impl "gemm_fused": one Triton kernel (kernels/dense_gemm.py swiglu_gemm_tma) computes the a and b
# columns of an N tile from one read of x (two fp32 accumulators, the ascending k16 mma chain over K,
# no split-K: bitwise equal to cuBLAS's nvjet GEMMs, experiments/czeo/gemm_exact_probe.py jobs 859,
# 864, 882, 885) and applies silu_mul2's rounding in the epilogue, so the a / b intermediates are never
# written. (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, warps, stages) by token count M, measured on RTX PRO
# 6000 (SM120) at the served M (job 885 sweep): below MIN_M the fused kernel is slower than cuBLAS +
# silu_mul2 (M 1288: 0.583 vs 0.535 ms), so those M keep the "fused" path.
GEMM_FUSED_MIN_M = 4096
GEMM_FUSED_CONFIG = (128, 64, 32, 8, 4, 3)


def gemm_fused_supported(x: Tensor, a_weight: Tensor, b_weight: Tensor) -> bool:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and a_weight.dtype == x.dtype
            and b_weight.dtype == x.dtype and a_weight.shape == b_weight.shape
            and a_weight.is_contiguous() and b_weight.is_contiguous() and x.stride(-1) == 1):
        return False
    bm, bn, bk = GEMM_FUSED_CONFIG[:3]
    N, K = a_weight.shape
    if N % bn or K % bk or x.shape[-1] != K:
        return False
    # TMA: 16-byte aligned base and row stride (x is a row view of the block's ln_out buffer)
    x2 = x.reshape(-1, K)
    return (x2.stride(0) * x2.element_size()) % 16 == 0 and x2.data_ptr() % 16 == 0 \
        and a_weight.data_ptr() % 16 == 0 and b_weight.data_ptr() % 16 == 0


@ops.implement("praxis.dense_swiglu", "gemm_fused")
def dense_swiglu_gemm_fused(x: Tensor, a_weight: Tensor, b_weight: Tensor) -> Tensor:
    M = x.numel() // x.shape[-1]
    if M < GEMM_FUSED_MIN_M or not gemm_fused_supported(x, a_weight, b_weight):
        return dense_swiglu_fused(x, a_weight, b_weight)
    from .dense_gemm import swiglu_gemm_tma
    return swiglu_gemm_tma(x, a_weight, b_weight, GEMM_FUSED_CONFIG)
