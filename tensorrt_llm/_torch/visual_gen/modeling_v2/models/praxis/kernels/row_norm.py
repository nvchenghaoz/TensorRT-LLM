"""CUDA row kernels (csrc/row_norm.cu): register-resident block_rms_norm and residual_norm at
N = 3072 in the running torch's F.rms_norm order (kernels/rms_norm.torch_order: 32 threads per row under torch
2.15, 128 under 2.14), vectorized silu_mul / silu_mul2. Bitwise equal to main's Triton kernels (kernels/rms_norm.py,
kernels/residual_norm.py, ops/silu_mul.py, kernels/swiglu.py) and to the reference ops; every call returns
None where the CUDA kernel does not cover the inputs, and the caller takes main's kernel.

Built once per machine with load_extension, cuda flags ("-O3",) (no -use_fast_math: IEEE add / mul / div
intrinsics, accurate expf, no flush to zero). Launches pass raw pointers on torch's current stream.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from ..runtime.extension import load_extension

_ROOT = Path(__file__).resolve().parents[1]   # the praxis target
CUDA_FLAGS = ("-O3",)
N_COLS = 3072
# Rows per CTA (128 threads per row), from the kernel-time sweep (experiments/czeo/row108/stage0.py --queued 10,
# job 1860: back-to-back launches): block_rms_norm 1 below 3000 rows, 2 from there (4 is slower everywhere);
# residual_norm 1 (ADD and MOD).
ROWS_PER_BLOCK = None       # None: by row count (_brn_rpb); 1, 2 or 4 forces it (benchmarks)
RES_ROWS_PER_BLOCK = 1      # residual_norm without the decoder modulation
RES_MOD_ROWS_PER_BLOCK = 1  # residual_norm with it
SILU_MAX_THREADS = 512
# silu_mul serves the CUDA kernel from this many rows: below it (the first call's encoder 1092 / 1279 / 1280 rows)
# the served first-call sequence is not faster with it, though each launch is (op_trace_pair.py --ablate, job
# 1923: first 2.866 -> 2.864 ms with the gate, 2.876 without; later 7.107 -> 7.051, video 11.332 -> 11.275).
SILU_MIN_ROWS = 2000
SILU_MAX_BLOCKS = 0         # unused (one row per grid y, its 8-column vectors over grid x)


# block_rms_norm serves the CUDA kernel below this many rows only: at the first call's batched decoder pair
# (2 x 4372 rows, 107 MB in + out, about the L2) main's two-pass Triton kernel is faster in the served sequence
# (experiments/czeo/row108/op_trace_pair.py, job 1877: 12 calls 0.806 vs 0.737 ms GPU time), while every encoder
# row count (1092 .. 3472) is faster on the CUDA kernel.
BRN_MAX_ROWS = 6000


# Rows per CTA at 32 threads per row (torch 2.15's QuACK order: one warp per row, 128-thread CTAs).
WARP_ROWS_PER_BLOCK = 4


def _threads() -> int | None:
    """Threads per row of the running torch's F.rms_norm order at N = 3072 (kernels/rms_norm.torch_order) where
    the CUDA kernels follow it (32 or 128); None otherwise (the callers take main's kernels)."""
    from .rms_norm import row_threads, torch_order

    t = row_threads(N_COLS, torch_order())
    return t if t in (32, 128) else None


def _brn_rpb(rows: int, threads: int = 128) -> int:
    if threads == 32:
        return WARP_ROWS_PER_BLOCK
    if ROWS_PER_BLOCK is not None:
        return int(ROWS_PER_BLOCK)
    return 1 if rows < 3000 else 2


def _silu_threads(h8: int) -> int:
    # the largest multiple of 32 <= SILU_MAX_THREADS dividing the row's vectors (no idle lanes), else 256
    for t in range(SILU_MAX_THREADS, 31, -32):
        if h8 % t == 0:
            return t
    return min(256, h8)
ENABLED = [True]        # tests / benchmarks: False makes every call return None (main's kernels)
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_extension("praxis_row_norm", ["csrc/row_norm.cu"], _ROOT, cuda_flags=CUDA_FLAGS)
        print(f"praxis_row_norm: built/loaded with extra_cuda_cflags {list(CUDA_FLAGS)}", flush=True)
    return _EXT


def _rows_view(t: Tensor):
    """(rows, row stride) of a bf16 CUDA tensor whose last dim is N_COLS with unit stride and whose leading dims
    collapse to one row stride; 8-byte aligned rows. None otherwise."""
    if t.dtype != torch.bfloat16 or not t.is_cuda or t.shape[-1] != N_COLS or t.stride(-1) != 1:
        return None
    if t.dim() == 1:
        return None
    rows = t.numel() // N_COLS
    sr = t.stride(-2)
    # the leading dims must be one stride sequence over rows (true for contiguous and [1, R, C] views)
    expect = sr * t.shape[-2]
    for d in range(t.dim() - 3, -1, -1):
        if t.shape[d] != 1 and t.stride(d) != expect:
            return None
        expect *= t.shape[d]
    if sr % 4 or t.data_ptr() % 8:
        return None
    return rows, sr


def block_rms_norm(x: Tensor, weight: Tensor, s: Tensor | None, eps: float = 1e-6) -> Tensor | None:
    """kernels/rms_norm.block_rms_norm (no stats) for x [..., 3072] bf16; None where not covered."""
    if not ENABLED[0]:
        return None
    rv = _rows_view(x)
    if (rv is None or weight.dtype != torch.bfloat16 or weight.shape != (N_COLS,) or weight.stride(0) != 1
            or weight.data_ptr() % 8 or weight.device != x.device):
        return None
    if s is not None and (s.dtype != torch.bfloat16 or s.dim() != 0 or s.device != x.device):
        return None
    rows, sx = rv
    threads = _threads()
    if rows >= BRN_MAX_ROWS or threads is None:
        return None
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        ext().block_rms_norm(x.data_ptr(), weight.data_ptr(), s.data_ptr() if s is not None else 0,
                             out.data_ptr(), rows, sx, N_COLS, float(eps), s is not None,
                             _brn_rpb(rows, threads), threads)
    return out


def _seq_ok(t: Tensor) -> bool:
    # [1, R, C] or [R, C] bf16 rows (kernels/residual_norm.rows_ok), 8-byte aligned rows
    return (t.dtype == torch.bfloat16 and t.is_cuda and t.shape[-1] == N_COLS and t.stride(-1) == 1
            and (t.dim() == 2 or (t.dim() == 3 and t.shape[0] == 1))
            and t.stride(-2) % 4 == 0 and t.data_ptr() % 8 == 0)


def residual_norm(xs: list[Tensor], weight: Tensor, s: Tensor, eps: float = 1e-6, *,
                  ds: list[Tensor] | None = None, shifts: list[Tensor] | None = None,
                  scales: list[Tensor] | None = None, n_reg: int = 0, grid_hw: tuple[int, int] = (1, 1),
                  lo_hw: tuple[int, int] = (1, 1), patch: tuple[int, int] = (1, 1),
                  store_x: bool = True):
    """kernels/residual_norm.residual_norm at C = 3072 (the same arguments and outputs); None where the CUDA
    kernel does not cover the inputs (the caller runs main's Triton kernel)."""
    if not ENABLED[0]:
        return None
    x0 = xs[0]
    threads = _threads()
    if x0.shape[-1] != N_COLS or weight.data_ptr() % 8 or threads is None:
        return None
    seqs = list(xs) + list(ds or ()) + list(shifts or ()) + list(scales or ())
    if not all(_seq_ok(t) for t in seqs):
        return None
    x1 = xs[1] if len(xs) == 2 else x0
    n0 = x0.shape[-2]
    rows = n0 + (x1.shape[-2] if len(xs) == 2 else 0)
    add = ds is not None
    d0, d1 = (ds[0], ds[-1]) if add else (x0, x1)
    mod = shifts is not None
    sh0, sh1 = (shifts[0], shifts[-1]) if mod else (x0, x1)
    sc0, sc1 = (scales[0], scales[-1]) if mod else (x0, x1)
    y = torch.empty((1, rows, N_COLS), dtype=x0.dtype, device=x0.device)
    xo = torch.empty((1, rows, N_COLS), dtype=x0.dtype, device=x0.device) if store_x else y
    if rows:
        ext().residual_norm(
            [x0.data_ptr(), x1.data_ptr(), d0.data_ptr(), d1.data_ptr(), sh0.data_ptr(), sh1.data_ptr(),
             sc0.data_ptr(), sc1.data_ptr(), xo.data_ptr(), weight.data_ptr(), s.data_ptr(), y.data_ptr()],
            [n0, x0.stride(-2), x1.stride(-2), d0.stride(-2), d1.stride(-2), sh0.stride(-2), sh1.stride(-2),
             sc0.stride(-2), sc1.stride(-2), N_COLS, N_COLS, rows, n_reg, grid_hw[0] * grid_hw[1], grid_hw[1],
             lo_hw[0] * lo_hw[1], lo_hw[1], patch[0], patch[1]],
            float(eps), add, mod, store_x,
            WARP_ROWS_PER_BLOCK if threads == 32 else RES_MOD_ROWS_PER_BLOCK if mod else RES_ROWS_PER_BLOCK, threads)
    return (xo if store_x else None), y


def _silu_ok(t: Tensor, h: int) -> bool:
    return (t.dtype == torch.bfloat16 and t.is_cuda and t.dim() == 2 and t.stride(1) == 1
            and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0 and h % 8 == 0)


def silu_mul(gu: Tensor) -> Tensor | None:
    """ops/silu_mul.silu_mul (gu [T, 2H], gate then up columns) -> [T, H]; None where not covered."""
    if not ENABLED[0] or gu.dim() != 2:
        return None
    t, two_h = gu.shape
    h = two_h // 2
    if two_h % 2 or t >= 65536 or t < SILU_MIN_ROWS or not _silu_ok(gu, h):
        return None
    out = torch.empty(t, h, dtype=gu.dtype, device=gu.device)
    if t:
        p = gu.data_ptr()
        ext().silu_mul(p, p + 2 * h, out.data_ptr(), t, h, gu.stride(0), gu.stride(0), _silu_threads(h // 8),
                       SILU_MAX_BLOCKS)
    return out


def silu_mul2(a: Tensor, b: Tensor) -> Tensor | None:
    """kernels/swiglu.silu_mul2 (a, b [..., H]) -> contiguous [..., H]; None where not covered. Not served: at the
    dense SwiGLU's H = 11520 it is slower than main's Triton kernel (job 1868: 12.3 vs 10.6 us at M 1092), so
    kernels/swiglu.py keeps that kernel; this stays for the stage-0 comparison."""
    if not ENABLED[0] or a.shape != b.shape or a.dim() < 2:
        return None
    h = a.shape[-1]
    a2, b2 = a.reshape(-1, h), b.reshape(-1, h)
    if not (_silu_ok(a2, h) and _silu_ok(b2, h)):
        return None
    t = a2.shape[0]
    if t >= 65536:
        return None
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    if t:
        ext().silu_mul(a2.data_ptr(), b2.data_ptr(), out.data_ptr(), t, h, a2.stride(0), b2.stride(0),
                       _silu_threads(h // 8), SILU_MAX_BLOCKS)
    return out
