"""Row-mapped adaLN modulate (Triton): ``out[t] = x[t] * bf16(1 + scale[r]) + shift[r]``, r = map(t).

Bitwise the eager chain ``(x.float() * (1 + scale).float() + shift.float()).to(bf16)``:
``1 + scale`` rounds to bf16 (torch's bf16 add), the product and the sum round separately in fp32
(explicit ``.rn`` ops, so no FMA contraction; IEEE, subnormals kept: kernels/ieee.py, since libdevice's
are FTZ under Triton), the result rounds to bf16 (RN-even).

Row maps (``MODE``):
  0  chunk rows     r = t // tokens_per_row (encoder / decoder-input timestep modulation)
  1  decoder grid   r = 0 on the ``n_reg`` registers; a video token (f, Y, X) of the decoder grid
                    (H x W per frame) reads 1 + f * h * w + (Y // ph) * w + X // pw, the low-res
                    conditioning row it was upsampled from (row 0 = the zero row's output)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from . import ieee

from .launch import FastKernel

_BLOCK_T = 4
_BLOCK_C = 1024
_NUM_WARPS = 4


@triton.jit
def _modulate_rows_kernel(
    x_ptr, shift_ptr, scale_ptr, out_ptr,
    T, C, x_stride, shift_stride, scale_stride, out_stride,
    tokens_per_row, n_reg, plane, width, lo_plane, lo_width,
    x_bstride, shift_bstride, scale_bstride, out_bstride,
    MODE: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    x_ptr += pid_b * x_bstride
    shift_ptr += pid_b * shift_bstride
    scale_ptr += pid_b * scale_bstride
    out_ptr += pid_b * out_bstride
    rows = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = rows < T
    mask = rmask[:, None] & (cols < C)[None, :]
    if MODE == 0:
        src = rows // tokens_per_row
    else:
        u = tl.maximum(rows - n_reg, 0)
        f = u // plane
        rem = u - f * plane
        yy = rem // width
        xx = rem - yy * width
        src = 1 + f * lo_plane + (yy // PH) * lo_width + xx // PW
        src = tl.where(rows < n_reg, 0, src)
    src = tl.where(rmask, src, 0)
    x = tl.load(x_ptr + rows[:, None] * x_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + src[:, None] * shift_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + src[:, None] * scale_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = ieee.add_rn(sc, 1.0).to(tl.bfloat16).to(tl.float32)
    out = ieee.add_rn(ieee.mul_rn(x, s1), sh)
    tl.store(out_ptr + rows[:, None] * out_stride + cols[None, :], out.to(tl.bfloat16), mask=mask)


_MODULATE_ROWS = FastKernel(_modulate_rows_kernel, "pppp iiiiii iiiiii iiii", num_warps=_NUM_WARPS)


def _rows2d(t: Tensor, c: int) -> Tensor:
    """``[1, R, C]`` (any row stride, unit column stride) as a 2D view."""
    t2 = t.reshape(-1, c) if t.dim() != 2 else t
    if t2.stride(-1) != 1:
        t2 = t2.contiguous()
    return t2


def _launch(x: Tensor, shift: Tensor, scale: Tensor, *, mode: int, tokens_per_row: int = 1, n_reg: int = 0,
            grid_hw: tuple[int, int] = (1, 1), lo_hw: tuple[int, int] = (1, 1),
            patch: tuple[int, int] = (1, 1)) -> Tensor:
    c = x.shape[-1]
    x2 = _rows2d(x, c)
    sh2, sc2 = _rows2d(shift, c), _rows2d(scale, c)
    t = x2.shape[0]
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    out2 = out.view(-1, c)
    grid = (triton.cdiv(t, _BLOCK_T), triton.cdiv(c, _BLOCK_C), 1)
    _MODULATE_ROWS(
        grid,
        (x2, sh2, sc2, out2,
         t, c, x2.stride(0), sh2.stride(0), sc2.stride(0), out2.stride(0),
         tokens_per_row, n_reg, grid_hw[0] * grid_hw[1], grid_hw[1], lo_hw[0] * lo_hw[1], lo_hw[1],
         0, 0, 0, 0),
        (mode, patch[0], patch[1], _BLOCK_T, _BLOCK_C),
    )
    return out


def _unit_cols(t: Tensor) -> Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def modulate_decoder_grid_batched(x: Tensor, shift: Tensor, scale: Tensor, *, n_reg: int,
                                  grid_hw: tuple[int, int], lo_hw: tuple[int, int],
                                  patch: tuple[int, int]) -> Tensor:
    """:func:`modulate_decoder_grid` of B sequences in one launch: x ``[B, N, C]`` (any batch stride, 0
    for one input broadcast to every sequence; unit column stride), shift / scale ``[B, 1 + F * h * w, C]``
    (sequence b's rows); returns ``[B, N, C]`` contiguous, sequence b bitwise its own B=1 call."""
    x, shift, scale = _unit_cols(x), _unit_cols(shift), _unit_cols(scale)
    b, t, c = x.shape
    out = torch.empty((b, t, c), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(t, _BLOCK_T), triton.cdiv(c, _BLOCK_C), b)
    _MODULATE_ROWS(
        grid,
        (x, shift, scale, out,
         t, c, x.stride(1), shift.stride(1), scale.stride(1), out.stride(1),
         1, n_reg, grid_hw[0] * grid_hw[1], grid_hw[1], lo_hw[0] * lo_hw[1], lo_hw[1],
         x.stride(0), shift.stride(0), scale.stride(0), out.stride(0)),
        (1, patch[0], patch[1], _BLOCK_T, _BLOCK_C),
    )
    return out


def modulate_chunk_rows(x: Tensor, shift: Tensor, scale: Tensor, tokens_per_row: int) -> Tensor:
    """x ``[1, T, C]``, shift / scale ``[1, R, C]`` with ``T == R * tokens_per_row``."""
    return _launch(x, shift, scale, mode=0, tokens_per_row=tokens_per_row)


def modulate_decoder_grid(x: Tensor, shift: Tensor, scale: Tensor, *, n_reg: int, grid_hw: tuple[int, int],
                          lo_hw: tuple[int, int], patch: tuple[int, int]) -> Tensor:
    """x ``[1, n_reg + F * H * W, C]``; shift / scale ``[1, 1 + F * h * w, C]`` (row 0: registers)."""
    return _launch(x, shift, scale, mode=1, n_reg=n_reg, grid_hw=grid_hw, lo_hw=lo_hw, patch=patch)
