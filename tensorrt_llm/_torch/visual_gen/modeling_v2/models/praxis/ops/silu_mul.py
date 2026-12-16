"""One-launch SwiGLU activation for the shared expert: bf16(bf16(silu(gate)) * up).

silu_mul(gu): gu [T, 2H] (gate columns then up columns, last dim contiguous, any row stride) ->
[T, H] contiguous, in gu's dtype. Replaces eager `F.silu(gate) * up` (two launches and a
[T, H] intermediate round trip) with one launch and rounds exactly where eager torch does:

  s   = round(x / (1 + expf(-x)))          torch's silu: fp32 opmath, IEEE division, accurate expf
  out = round(float(s) * float(up))        torch's mul: fp32 opmath (bf16 x bf16 is exact in fp32)

expf is libdevice's __nv_expf (what nvcc compiles expf to without fast-math, as PyTorch builds),
the division is div_rn (Triton's `/` would be the approximate div.full), the casts round to
nearest even. Bitwise equal to eager for every bf16 gate (the check sweeps all 65536 patterns).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _libdevice
except ImportError:   # older Triton
    from triton.language.extra.cuda import libdevice as _libdevice

from ..kernels.launch import FastKernel

BLOCK = 256   # H = 1280 = 5 blocks per row, no masked lanes


@triton.jit
def _silu_mul_kernel(gu_ptr, out_ptr, row_stride, H: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < H
    g = tl.load(gu_ptr + t * row_stride + c, mask=mask, other=0.0)
    u = tl.load(gu_ptr + t * row_stride + H + c, mask=mask, other=0.0)
    x = g.to(tl.float32)
    s = tl.math.div_rn(x, 1.0 + _libdevice.exp(-x)).to(out_ptr.dtype.element_ty)
    y = (s.to(tl.float32) * u.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t * H + c, y, mask=mask)


_SILU_MUL = FastKernel(_silu_mul_kernel, "pp i", num_warps=2)


def supported(gu: torch.Tensor) -> bool:
    return (gu.is_cuda and gu.dim() == 2 and gu.dtype in (torch.bfloat16, torch.float16)
            and gu.stride(1) == 1 and gu.shape[1] % 2 == 0)


def silu_mul(gu: torch.Tensor) -> torch.Tensor:
    """The served path: the CUDA kernel (kernels/row_norm.py, 8 bf16 per thread step; bitwise this Triton
    kernel and eager over every bf16 gate) where it covers gu (bf16, H % 8 == 0, 16-byte aligned rows), else
    :func:`silu_mul_triton`."""
    if gu.dtype == torch.bfloat16:
        from ..kernels import row_norm
        out = row_norm.silu_mul(gu)
        if out is not None:
            return out
    return silu_mul_triton(gu)


def silu_mul_triton(gu: torch.Tensor) -> torch.Tensor:
    T, two_h = gu.shape
    H = two_h // 2
    out = torch.empty(T, H, dtype=gu.dtype, device=gu.device)
    if T:
        _SILU_MUL((T, triton.cdiv(H, BLOCK)), (gu, out, gu.stride(0)), (H, BLOCK))
    return out
