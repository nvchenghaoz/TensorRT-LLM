"""Idea 243 (S1, PRAXIS_VAE_DS_GATHER): the encoder downsample2d's ``ZeroPad2d((0, 1, 0, 1))`` input as one Triton
gather straight into a channels-last padded buffer for its stride-2 Conv2d.

Main: ``x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)`` (a view), ``ZeroPad2d`` (a full NCHW padded copy), then
cudnn's nchwToNhwc transpose of it, the conv and nhwcToNchw of the output. Here one kernel reads x in its own
strides and writes ``[N, h + 1, w + 1, c]`` (logical ``[N, c, h + 1, w + 1]``, channels-last strides) with zeros
in the last row and column: a pure fp16 copy, its values bitwise by construction. The conv then runs on it with
the fp16 weight and bias autocast casts the module's to (bf16 -> fp16, exact). Kept per input key only where its
first sight shows torch.equal with main's module (vae_fused._ds_gather).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _pad_cl_kernel(x_ptr, o_ptr, T, C, H, W, sb, st, sc, sh, sw,
                   BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_nh = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)
    hp = H + 1
    wp = W + 1
    n = pid_nh // hp
    h = pid_nh % hp
    b = n // T
    t = n % T
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    w2 = w_off[:, None]
    c2 = c_off[None, :]
    src = (x_ptr + b.to(tl.int64) * sb + t.to(tl.int64) * st + c2.to(tl.int64) * sc
           + h.to(tl.int64) * sh + w2.to(tl.int64) * sw)
    valid = (w2 < W) & (c2 < C) & (h < H)
    v = tl.load(src, mask=valid, other=0.0)
    dst = o_ptr + (pid_nh.to(tl.int64) * wp + w2.to(tl.int64)) * C + c2
    tl.store(dst, v, mask=(w2 < wp) & (c2 < C))


def pad_cl(x: Tensor, out: Tensor | None = None) -> Tensor:
    """x: the 5D ``[b, c, t, h, w]`` resblock output (any strides). Returns ``ZeroPad2d((0,1,0,1))`` of
    ``x.permute(0,2,1,3,4).reshape(b*t, c, h, w)`` as a ``[b*t, c, h+1, w+1]`` tensor with channels-last strides."""
    b, c, t, h, w = x.shape
    n = b * t
    if out is None:
        out = torch.empty((n, h + 1, w + 1, c), device=x.device, dtype=x.dtype)
    sb, sc, st, sh, sw = x.stride()
    BW, BC = 64, 32
    grid = (n * (h + 1), triton.cdiv(w + 1, BW), triton.cdiv(c, BC))
    _pad_cl_kernel[grid](x, out, t, c, h, w, sb, st, sc, sh, sw, BLOCK_W=BW, BLOCK_C=BC, num_warps=4)
    return out.permute(0, 3, 1, 2)


def ds_conv(x: Tensor, w16: Tensor, b16: Tensor | None, stride, dilation, groups) -> Tensor:
    """The downsample2d resample on x (5D): gather + conv2d; the output in main's (NCHW contiguous) strides."""
    p = pad_cl(x)
    y = torch.nn.functional.conv2d(p, w16, b16, stride, 0, dilation, groups)
    return y.contiguous()
