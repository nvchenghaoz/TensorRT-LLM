"""Fused sigmoid gate + head -> token transpose of GatedAttention's output (op `praxis.attn_gate_merge`).

Replaces gate_logits.sigmoid() (+ permute / reshape copy), the bf16 product attn * gate and the
permute(0, 2, 1, 3).reshape copy to token-major with one kernel: read attn [B, H, N, D] (any strides,
channel stride 1) and the gate logits [B, N, H] once, write out [B, N, H * D] contiguous.

Numerics (bitwise equal to the reference, every finite bf16 logit checked): torch's bf16 sigmoid is
1 / (1 + expf(-x)) in fp32 rounded to bf16. Here: libdevice exp (__nv_expf, the accurate expf; it
differs from the non-FTZ build only where exp(-x) is subnormal, where 1 + exp(-x) rounds to 1 either
way), a plain fp32 add and div.rn.f32 (IEEE, no flush to zero: subnormal gates for x <= -87.5 are
kept, as torch keeps them); the product is one fp32 mul of the two bf16 values, rounded to bf16.
Compiled with enable_fp_fusion=False.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..runtime import ops

from ..components.layers import attn_gate_merge_ref
from .launch import FastKernel

try:
    from triton.language.extra import libdevice
except ImportError:  # older triton
    from triton.language.extra.cuda import libdevice


@triton.jit
def _div_rn(a, b):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _gate_merge_kernel(a_ptr, g_ptr, out_ptr, N,
                       sa_b, sa_h, sa_n, sg_b, sg_n, sg_h,
                       H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    n = (pid * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    nmask = n < N
    d = tl.arange(0, D)
    logit = tl.load(g_ptr + b * sg_b + n * sg_n + h * sg_h, mask=nmask, other=0.0).to(tl.float32)
    gate = _div_rn(tl.full((BLOCK_T,), 1.0, tl.float32), 1.0 + libdevice.exp(-logit))
    gate = gate.to(tl.bfloat16).to(tl.float32)
    m = nmask[:, None]
    a = tl.load(a_ptr + b * sa_b + h * sa_h + n[:, None] * sa_n + d[None, :], mask=m, other=0.0).to(tl.float32)
    o = a * gate[:, None]
    tl.store(out_ptr + b * N * H * D + n[:, None] * (H * D) + h * D + d[None, :],
             o.to(out_ptr.dtype.element_ty), mask=m)


BLOCK_T = 32
_GATE_MERGE = FastKernel(_gate_merge_kernel, "ppp i iii iii", num_warps=4, enable_fp_fusion=False)


def supported(attn: Tensor, gate_logits: Tensor) -> bool:
    if not (attn.is_cuda and attn.dtype == torch.bfloat16 and gate_logits.dtype == torch.bfloat16
            and attn.dim() == 4 and gate_logits.dim() == 3 and attn.stride(-1) == 1):
        return False
    b, h, n, d = attn.shape
    return gate_logits.shape == (b, n, h) and 16 <= d <= 256 and d & (d - 1) == 0


@ops.implement("praxis.attn_gate_merge", "triton")
def attn_gate_merge_triton(attn: Tensor, gate_logits: Tensor, out: Tensor | None = None) -> Tensor:
    if not supported(attn, gate_logits):
        return attn_gate_merge_ref(attn, gate_logits, out)
    b, h, n, d = attn.shape
    if out is not None and (out.shape != (b, n, h * d) or out.dtype != attn.dtype or not out.is_contiguous()):
        return attn_gate_merge_ref(attn, gate_logits, out)
    if out is None:   # else: a contiguous slot of a larger buffer (one pass of the batched decoder pair)
        out = torch.empty(b, n, h * d, dtype=attn.dtype, device=attn.device)
    grid = (triton.cdiv(n, BLOCK_T), h, b)
    _GATE_MERGE(grid, (attn, gate_logits, out, n,
                       attn.stride(0), attn.stride(1), attn.stride(2),
                       gate_logits.stride(0), gate_logits.stride(1), gate_logits.stride(2)),
                (h, d, BLOCK_T))
    return out
