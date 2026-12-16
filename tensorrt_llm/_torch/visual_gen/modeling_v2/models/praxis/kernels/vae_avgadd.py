"""The VAE encoder's ``x + AvgDown3D(x_copy)`` (diffusers' WanResidualDownBlock shortcut) as one Triton kernel.

Main: AvgDown3D pads the time axis (front, zeros) to a multiple of ``factor_t``, views the input as
``(B, C, T/ft, ft, H/fs, fs, W/fs, fs)``, copies it permuted to ``(B, C, ft, fs, fs, T/ft, H/fs, W/fs)``
(a full D2D pass), views that as ``(B, out_channels, group_size, T/ft, H/fs, W/fs)`` and means over the group
(torch's MeanOps for fp16: fp32 accumulation starting from 0, the group's elements in index order, times the fp32
factor 1/g), rounds to fp16; then the block adds it to ``x`` (fp32 opmath, one fp16 rounding).

Here each output element gathers its group straight from ``x_copy`` (group element j of output channel o is the
permuted tensor's channel ``o * g + j`` = input channel ``(o*g + j) // (ft*fs*fs)`` at tap ``(o*g + j) % (ft*fs*fs)``
= (time tap, row tap, column tap)), sums it in fp32 in the same order from 0, multiplies by 1/g, rounds to fp16,
adds ``x``'s element in fp32 and rounds once to fp16, written through the output strides main's add gives. IEEE
non-FTZ adds / multiplies (:mod:`ieee`), no FMA contraction. The caller keeps it only where it is torch.equal with
main's expression (vae_fused._avg_add).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .ieee import add_rn, mul_rn


@triton.jit
def _avg_add_kernel(x_ptr, s_ptr, o_ptr, Ho, Wo, pad_t,
                    xs_c, xs_t, xs_h, xs_w, ss_c, ss_t, ss_h, ss_w, os_c, os_t, os_h, os_w,
                    G: tl.constexpr, FT: tl.constexpr, FS: tl.constexpr, INV: tl.constexpr,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64)
    o = tl.program_id(2).to(tl.int64)
    n = pid * BLOCK + tl.arange(0, BLOCK)
    mask = n < Ho * Wo
    h = (n // Wo).to(tl.int64)
    w = (n % Wo).to(tl.int64)
    FAC: tl.constexpr = FT * FS * FS
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(G):
        cc = o * G + j
        c = cc // FAC
        r = cc % FAC
        ti = r // (FS * FS)
        hi = (r // FS) % FS
        wi = r % FS
        tin = t * FT + ti - pad_t
        off = c * ss_c + tin * ss_t + (h * FS + hi) * ss_h + (w * FS + wi) * ss_w
        v = tl.load(s_ptr + off, mask=mask & (tin >= 0), other=0.0).to(tl.float32)
        acc = add_rn(acc, v)
    m16 = mul_rn(acc, tl.full([BLOCK], INV, tl.float32)).to(tl.float16)
    xv = tl.load(x_ptr + o * xs_c + t * xs_t + h * xs_h + w * xs_w, mask=mask, other=0.0).to(tl.float32)
    y = add_rn(xv, m16.to(tl.float32)).to(tl.float16)
    tl.store(o_ptr + o * os_c + t * os_t + h * os_h + w * os_w, y, mask=mask)


def geometry(x: Tensor, x_copy: Tensor, avg) -> tuple | None:
    """(group size, factor_t, factor_s, pad_t, output shape) of ``x + avg(x_copy)``, or None where the kernel
    does not apply (dtypes, batch, shapes)."""
    if not (x.is_cuda and x_copy.is_cuda and x.dim() == 5 and x_copy.dim() == 5 and x.dtype == torch.float16
            and x_copy.dtype == torch.float16 and x.shape[0] == 1 and x_copy.shape[0] == 1
            and x.device == x_copy.device):
        return None
    ft, fs, g = int(avg.factor_t), int(avg.factor_s), int(avg.group_size)
    _, C, T, H, W = x_copy.shape
    if g not in (1, 2, 4, 8, 16) or H % fs or W % fs or C * ft * fs * fs != avg.out_channels * g:
        return None
    pad_t = (ft - T % ft) % ft
    shape = (1, int(avg.out_channels), (T + pad_t) // ft, H // fs, W // fs)
    if tuple(x.shape) != shape:
        return None
    return g, ft, fs, pad_t, shape


def avg_add(x: Tensor, x_copy: Tensor, avg, out_stride: tuple, geo: tuple | None = None) -> Tensor:
    """``x + avg(x_copy)`` into a fresh fp16 tensor of strides ``out_stride`` (main's add output's)."""
    g, ft, fs, pad_t, shape = geo if geo is not None else geometry(x, x_copy, avg)
    out = torch.empty_strided(shape, out_stride, device=x.device, dtype=torch.float16)
    _, Co, To, Ho, Wo = shape
    block = 512
    grid = (triton.cdiv(Ho * Wo, block), To, Co)
    xs, ss, os_ = x.stride(), x_copy.stride(), out.stride()
    _avg_add_kernel[grid](x, x_copy, out, Ho, Wo, pad_t, xs[1], xs[2], xs[3], xs[4], ss[1], ss[2], ss[3], ss[4],
                          os_[1], os_[2], os_[3], os_[4], G=g, FT=ft, FS=fs, INV=1.0 / g, BLOCK=block,
                          num_warps=4)
    return out
