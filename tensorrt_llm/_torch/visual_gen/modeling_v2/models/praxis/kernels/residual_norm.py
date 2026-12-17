"""Residual-stream entry of a backbone block (Triton): a row prologue, then praxis.block_rms_norm, in one
kernel over the rows of one or two sequences (the lockstep passes), bitwise equal to the eager chain.

  v = x                                         (plain)
  v = bf16(x + d)                               ADD: torch's bf16 add (fp32 opmath, one rounding; an
                                                explicit IEEE add.rn.f32, so subnormal sums are kept as
                                                torch keeps them)
  v = bf16(v * bf16(1 + scale[r]) + shift[r])   MOD: the decoder-grid modulate of kernels/modulate.py
                                                (row map r = map(t), the same .rn ops, no FMA contraction)
  xo = v (optional store), y = bf16(bf16(w * (rstd * v)) * s)   the served block_rms_norm

Row t < n0 belongs to sequence 0 (pointers X0 / D0 / SH0 / SC0), the others to sequence 1 at local row
t - n0; xo and y are single [n0 + n1, N] buffers (row-major), which the callers split.

The sum of squares is reduced exactly as kernels/rms_norm.py's _block_rms_norm_kernel does (the running
torch's F.rms_norm order, kernels/rms_norm.torch_order: T threads per row, 32 under torch 2.15's QuACK or
128 under torch 2.14's vectorized_layer_norm; 4-wide vectors, a sequential fma per thread, row_tree), so y
is bitwise the served block_rms_norm of v. The row stays in registers between the two passes (J <= 8 tiles
of 128 vectors), so every input is read once and xo is never read back.

Launch: through kernels/launch.py's FastKernel (the JIT's CompiledKernel, cached per specialization and
launched directly); every int argument is excluded from value specialization (do_not_specialize), so
one binary serves every row count and stride in int32 range.

Every explicit fp32 add / mul / div / rsqrt is IEEE (kernels/ieee.py's non-FTZ PTX; libdevice's are FTZ
under Triton), so subnormal operands and results are kept as torch's eager kernels keep them.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from . import ieee
from .rms_norm import QUACK, VLN, row_threads, row_tree, torch_order  # noqa: F401

from .launch import FastKernel

_TILE = 128   # 4-vectors per register tile of a row (P)
_INTS = ("n0", "sx0", "sx1", "sd0", "sd1", "ssh0", "ssh1", "ssc0", "ssc1", "sxo", "sy", "n_reg", "plane",
         "width", "lo_plane", "lo_width")


@triton.jit
def _add_ieee(a, b):
    # fp32 a + b, round to nearest, subnormals kept (libdevice's add_rn flushes them here)
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _prologue(xrow, drow, shrow, scrow, idx, m, ADD: tl.constexpr, MOD: tl.constexpr):
    v = tl.load(xrow + idx, mask=m, other=0.0)
    if ADD:
        d = tl.load(drow + idx, mask=m, other=0.0)
        v = _add_ieee(v.to(tl.float32), d.to(tl.float32)).to(tl.bfloat16)
    if MOD:
        sh = tl.load(shrow + idx, mask=m, other=0.0).to(tl.float32)
        sc = tl.load(scrow + idx, mask=m, other=0.0).to(tl.float32)
        s1 = ieee.add_rn(sc, 1.0).to(tl.bfloat16).to(tl.float32)
        v = ieee.add_rn(ieee.mul_rn(v.to(tl.float32), s1), sh).to(tl.bfloat16)
    return v.to(tl.float32)


@triton.jit
def _chain2(acc, u):
    # u [T, 2]: acc += u0^2, then u1^2 (fma, as torch)
    a, b = tl.split(u)
    acc = tl.fma(a, a, acc)
    return tl.fma(b, b, acc)


@triton.jit
def _chain4(acc, u):
    # u [T, b0, b1] (element e = 2 b1 + b0): e = 0 .. 3 in order
    lo, hi = tl.split(u)
    return _chain2(_chain2(acc, lo), hi)


@triton.jit
def _chain8(acc, u):
    lo, hi = tl.split(u)
    return _chain4(_chain4(acc, lo), hi)


@triton.jit
def _chain16(acc, u):
    lo, hi = tl.split(u)
    return _chain8(_chain8(acc, lo), hi)


@triton.jit
def _chain32(acc, u):
    lo, hi = tl.split(u)
    return _chain16(_chain16(acc, lo), hi)


@triton.jit
def _chain64(acc, u):
    lo, hi = tl.split(u)
    return _chain32(_chain32(acc, lo), hi)


@triton.jit
def _sq_acc(v, acc, xo, idx, N: tl.constexpr, P: tl.constexpr, T: tl.constexpr, STORE_X: tl.constexpr):
    # store the prologue's value; add the tile's val * val to the T threads' sums in order (fma, as torch).
    # Thread t of the reduction holds vectors t, t + T, ..: of a tile's P vectors (q * T + t, q < P / T) it
    # takes q = 0, 1, .. in turn, each vector's 4 elements in column order.
    if STORE_X:
        tl.store(xo + idx, v.to(tl.bfloat16), mask=idx < N)
    if T == P:
        a, b = tl.split(tl.reshape(v, [T, 2, 2]))   # a: columns 0, 2; b: columns 1, 3
        c0, c2 = tl.split(a)
        c1, c3 = tl.split(b)
        acc = tl.fma(c0, c0, acc)
        acc = tl.fma(c1, c1, acc)
        acc = tl.fma(c2, c2, acc)
        acc = tl.fma(c3, c3, acc)
    else:
        # [T, q, column]: element e = 4 q + column, then its bits as dims, lowest first (tl.split takes the last)
        Q: tl.constexpr = P // T
        u = tl.permute(tl.reshape(v, [Q, T, 4]), (1, 0, 2))
        if Q == 4:
            u = tl.permute(tl.reshape(u, [T, 2, 2, 2, 2]), (0, 4, 3, 2, 1))
            acc = _chain16(acc, u)
        elif Q == 8:
            u = tl.permute(tl.reshape(u, [T, 2, 2, 2, 2, 2]), (0, 5, 4, 3, 2, 1))
            acc = _chain32(acc, u)
        else:
            tl.static_assert(Q == 16, "8, 16, 32 or 128 threads per row")
            u = tl.permute(tl.reshape(u, [T, 2, 2, 2, 2, 2, 2]), (0, 6, 5, 4, 3, 2, 1))
            acc = _chain64(acc, u)
    return acc


@triton.jit
def _normalize(v, rstd, s, W, yrow, idx, N: tl.constexpr):
    m = idx < N
    w = 1.0 + tl.load(W + idx, mask=m, other=0.0).to(tl.float32)
    y = ieee.mul_rn(w, ieee.mul_rn(rstd, v)).to(tl.bfloat16)
    y = ieee.mul_rn(y.to(tl.float32), s).to(tl.bfloat16)
    tl.store(yrow + idx, y, mask=m)


@triton.jit(do_not_specialize=list(_INTS))
def _residual_norm_kernel(X0, X1, D0, D1, SH0, SH1, SC0, SC1, XO, W, S, Y,
                          n0, sx0, sx1, sd0, sd1, ssh0, ssh1, ssc0, ssc1, sxo, sy,
                          n_reg, plane, width, lo_plane, lo_width, eps,
                          N: tl.constexpr, P: tl.constexpr, T: tl.constexpr, J: tl.constexpr, ADD: tl.constexpr,
                          MOD: tl.constexpr, STORE_X: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    second = row >= n0
    local = tl.where(second, row - n0, row)
    xrow = tl.where(second, X1 + local * sx1, X0 + local * sx0)
    drow = tl.where(second, D1 + local * sd1, D0 + local * sd0)
    shrow = SH0
    scrow = SC0
    if MOD:
        # decoder grid row map (kernels/modulate.py MODE 1): registers read row 0
        u = tl.maximum(local - n_reg, 0)
        f = u // plane
        rem = u - f * plane
        yy = rem // width
        xx = rem - yy * width
        src = 1 + f * lo_plane + (yy // PH) * lo_width + xx // PW
        src = tl.where(local < n_reg, 0, src)
        shrow = tl.where(second, SH1 + src * ssh1, SH0 + src * ssh0)
        scrow = tl.where(second, SC1 + src * ssc1, SC0 + src * ssc0)
    t = tl.arange(0, P)
    i4 = tl.arange(0, 4)
    acc = tl.zeros([T], dtype=tl.float32)
    xo = XO + row * sxo
    # the row stays in registers as J <= 8 tiles of P 4-vectors (tile j: vectors j * P .. j * P + P - 1),
    # unrolled by hand; _sq_acc adds each tile to the T threads' sums in torch's order
    idx0 = 4 * t[:, None] + i4[None, :]
    v0 = _prologue(xrow, drow, shrow, scrow, idx0, idx0 < N, ADD, MOD)
    acc = _sq_acc(v0, acc, xo, idx0, N, P, T, STORE_X)
    if J > 1:
        idx1 = idx0 + 4 * P
        v1 = _prologue(xrow, drow, shrow, scrow, idx1, idx1 < N, ADD, MOD)
        acc = _sq_acc(v1, acc, xo, idx1, N, P, T, STORE_X)
    if J > 2:
        idx2 = idx0 + 8 * P
        v2 = _prologue(xrow, drow, shrow, scrow, idx2, idx2 < N, ADD, MOD)
        acc = _sq_acc(v2, acc, xo, idx2, N, P, T, STORE_X)
    if J > 3:
        idx3 = idx0 + 12 * P
        v3 = _prologue(xrow, drow, shrow, scrow, idx3, idx3 < N, ADD, MOD)
        acc = _sq_acc(v3, acc, xo, idx3, N, P, T, STORE_X)
    if J > 4:
        idx4 = idx0 + 16 * P
        v4 = _prologue(xrow, drow, shrow, scrow, idx4, idx4 < N, ADD, MOD)
        acc = _sq_acc(v4, acc, xo, idx4, N, P, T, STORE_X)
    if J > 5:
        idx5 = idx0 + 20 * P
        v5 = _prologue(xrow, drow, shrow, scrow, idx5, idx5 < N, ADD, MOD)
        acc = _sq_acc(v5, acc, xo, idx5, N, P, T, STORE_X)
    if J > 6:
        idx6 = idx0 + 24 * P
        v6 = _prologue(xrow, drow, shrow, scrow, idx6, idx6 < N, ADD, MOD)
        acc = _sq_acc(v6, acc, xo, idx6, N, P, T, STORE_X)
    if J > 7:
        idx7 = idx0 + 28 * P
        v7 = _prologue(xrow, drow, shrow, scrow, idx7, idx7 < N, ADD, MOD)
        acc = _sq_acc(v7, acc, xo, idx7, N, P, T, STORE_X)
    total = row_tree(acc, T)
    sigma2 = ieee.div_rn(total, N * 1.0)
    rstd = ieee.rsqrt(ieee.add_rn(sigma2, eps))
    s = tl.load(S).to(tl.bfloat16).to(tl.float32)
    yrow = Y + row * sy
    _normalize(v0, rstd, s, W, yrow, idx0, N)
    if J > 1:
        _normalize(v1, rstd, s, W, yrow, idx1, N)
    if J > 2:
        _normalize(v2, rstd, s, W, yrow, idx2, N)
    if J > 3:
        _normalize(v3, rstd, s, W, yrow, idx3, N)
    if J > 4:
        _normalize(v4, rstd, s, W, yrow, idx4, N)
    if J > 5:
        _normalize(v5, rstd, s, W, yrow, idx5, N)
    if J > 6:
        _normalize(v6, rstd, s, W, yrow, idx6, N)
    if J > 7:
        _normalize(v7, rstd, s, W, yrow, idx7, N)


_RESIDUAL_NORM = FastKernel(_residual_norm_kernel, "pppppppppppp iiiiiiiiiiiiiiii f", num_warps=4)


def rows_ok(t: Tensor, n: int) -> bool:
    """t is [R, n] or [1, R, n] bf16 with unit column stride (its rows at stride(-2))."""
    return (t.dtype == torch.bfloat16 and t.shape[-1] == n and t.stride(-1) == 1
            and (t.dim() == 2 or (t.dim() == 3 and t.shape[0] == 1)))


def threads(n: int) -> int | None:
    """The reduction's threads per row at width n under the running torch (kernels/rms_norm.torch_order),
    where this kernel follows it (128, 32, 16 or 8); None otherwise."""
    t = row_threads(n, torch_order())
    return t if t in (_TILE, 32, 16, 8) else None


def supported(n: int) -> bool:
    return n % (4 * 32) == 0 and n <= 4 * _TILE * 8 and threads(n) is not None


def residual_norm(xs: list[Tensor], weight: Tensor, s: Tensor, eps: float = 1e-6, *,
                  ds: list[Tensor] | None = None, shifts: list[Tensor] | None = None,
                  scales: list[Tensor] | None = None, n_reg: int = 0, grid_hw: tuple[int, int] = (1, 1),
                  lo_hw: tuple[int, int] = (1, 1), patch: tuple[int, int] = (1, 1),
                  store_x: bool = True) -> tuple[Tensor | None, Tensor]:
    """xs (and ds): one or two sequences of rows (rows_ok: [1, N_i, C] or [N_i, C], bf16, CUDA, one
    device); weight [C] bf16 contiguous; s 0-dim bf16; shifts / scales: per sequence [1, R, C] row views
    (decoder grid) or None; C passes supported(C). The callers check these. Returns (v or None,
    block_rms_norm(v)), each [1, sum N_i, C] over the sequences' rows in order."""
    x0 = xs[0]
    n = x0.shape[-1]
    x1 = xs[1] if len(xs) == 2 else x0
    n0 = x0.shape[-2]
    rows = n0 + (x1.shape[-2] if len(xs) == 2 else 0)
    add = ds is not None
    d0, d1 = (ds[0], ds[-1]) if add else (x0, x1)
    mod = shifts is not None
    sh0, sh1 = (shifts[0], shifts[-1]) if mod else (x0, x1)
    sc0, sc1 = (scales[0], scales[-1]) if mod else (x0, x1)
    y = torch.empty((1, rows, n), dtype=x0.dtype, device=x0.device)
    xo = torch.empty((1, rows, n), dtype=x0.dtype, device=x0.device) if store_x else y
    if rows:
        _RESIDUAL_NORM(
            (rows,),
            (x0, x1, d0, d1, sh0, sh1, sc0, sc1, xo, weight, s, y,
             n0, x0.stride(-2), x1.stride(-2), d0.stride(-2), d1.stride(-2), sh0.stride(-2), sh1.stride(-2),
             sc0.stride(-2), sc1.stride(-2), n, n, n_reg, grid_hw[0] * grid_hw[1], grid_hw[1],
             lo_hw[0] * lo_hw[1], lo_hw[1], float(eps)),
            (n, _TILE, threads(n), -(-n // (4 * _TILE)), add, mod, store_x, patch[0], patch[1]))
    return (xo if store_x else None), y
