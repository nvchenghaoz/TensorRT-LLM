"""Fused RMS-norm chains of Praxis-1 (Triton), one kernel per chain, the reference's roundings kept and
its reductions summed in torch's order, so the outputs are bitwise equal to the reference chains.

block_rms_norm   bf16(bf16(F.rms_norm(x.float(), weight=1 + w.float(), eps)) * s): the backbone's
                 ln_in / ln_out times the block scale s. The sum of squares is reduced in the order of
                 the running torch's F.rms_norm kernel (torch_order: torch 2.15's QuACK RMSNorm, 32
                 threads per row at N = 3072, or torch 2.14's vectorized_layer_norm, 128): 4-wide
                 vectors, a sequential fma per thread, then row_tree; sigma2 = sum / N,
                 rstd = rsqrtf(sigma2 + eps), y = w * (rstd * x).
expert_norm      the action expert's rms_norm: sq = bf16(x * x), mean = torch.mean(sq, dtype=fp32)
                 as torch's reduce kernel sums it (block width BW lanes, V-wide vectors with one
                 accumulator per vector slot, the slots combined in order, the shared-memory halving
                 tree down to a warp, then the shuffle-down tree with offsets 1 .. 16) times torch's
                 factor, rstd = rsqrtf(mean + eps), rn = bf16(x * rstd); optionally followed by AdaLN
                 (bf16((1 + scale) * rn), per element) or the tap scale (bf16(rn * w), per column).

Every explicit fp32 add / mul / div / rsqrt is kernels/ieee.py's non-FTZ PTX (libdevice's are FTZ under
Triton), so subnormal operands and results are kept as torch's eager kernels keep them.
"""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from ..runtime import settings as praxis_settings

from . import ieee

from .launch import FastKernel


@triton.jit
def row_tree(acc, T: tl.constexpr):
    """The sum of a row's T per-thread partials (acc [T]) in torch's order. T <= 32 (QuACK, torch >= 2.15): one
    lane group, lane l += lane l + T / 2, ..., + 1 (QuACK's butterfly adds the same lane pairs). T >= 64
    (vectorized_layer_norm, torch <= 2.14): the warp shuffle-down tree (offsets 16 .. 1), then the cross-warp
    halving tree (warp w += warp w + NW / 2, ..., + 1)."""
    if T <= 32:
        r = acc
        if T >= 32:
            r = tl.sum(tl.reshape(r, [2, 16]), axis=0)
        if T >= 16:
            r = tl.sum(tl.reshape(r, [2, 8]), axis=0)
        if T >= 8:
            r = tl.sum(tl.reshape(r, [2, 4]), axis=0)
        if T >= 4:
            r = tl.sum(tl.reshape(r, [2, 2]), axis=0)
        r = tl.sum(tl.reshape(r, [2, 1]), axis=0)
        total = tl.sum(r, axis=0)
    else:
        NW: tl.constexpr = T // 32
        r = tl.reshape(acc, [NW, 32])
        r = tl.sum(tl.reshape(r, [NW, 2, 16]), axis=1)
        r = tl.sum(tl.reshape(r, [NW, 2, 8]), axis=1)
        r = tl.sum(tl.reshape(r, [NW, 2, 4]), axis=1)
        r = tl.sum(tl.reshape(r, [NW, 2, 2]), axis=1)
        r = tl.sum(tl.reshape(r, [NW, 2, 1]), axis=1)
        r = tl.reshape(r, [NW])
        if NW >= 16:
            r = tl.sum(tl.reshape(r, [2, 8]), axis=0)
        if NW >= 8:
            r = tl.sum(tl.reshape(r, [2, 4]), axis=0)
        if NW >= 4:
            r = tl.sum(tl.reshape(r, [2, 2]), axis=0)
        if NW >= 2:
            r = tl.sum(tl.reshape(r, [2, 1]), axis=0)
        total = tl.sum(r, axis=0)
    return total


@triton.jit
def _block_rms_norm_kernel(X, W, S, Y, ST, stride_x, stride_y, eps, N: tl.constexpr, T: tl.constexpr,
                           J: tl.constexpr, FMA: tl.constexpr, HAS_S: tl.constexpr, STATS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    xrow = X + row * stride_x
    yrow = Y + row * stride_y
    t = tl.arange(0, T)
    i4 = tl.arange(0, 4)
    acc = tl.zeros([T], dtype=tl.float32)
    # thread t of torch's kernel reads vectors t, t + T, ... and adds val * val per element in order
    for j in tl.static_range(J):
        idx = 4 * (t[:, None] + T * j) + i4[None, :]
        v = tl.load(xrow + idx, mask=idx < N, other=0.0).to(tl.float32)
        a, b = tl.split(tl.reshape(v, [T, 2, 2]))   # a: columns 0, 2; b: columns 1, 3
        c0, c2 = tl.split(a)
        c1, c3 = tl.split(b)
        if FMA:
            acc = tl.fma(c0, c0, acc)
            acc = tl.fma(c1, c1, acc)
            acc = tl.fma(c2, c2, acc)
            acc = tl.fma(c3, c3, acc)
        else:
            acc = ieee.add_rn(acc, ieee.mul_rn(c0, c0))
            acc = ieee.add_rn(acc, ieee.mul_rn(c1, c1))
            acc = ieee.add_rn(acc, ieee.mul_rn(c2, c2))
            acc = ieee.add_rn(acc, ieee.mul_rn(c3, c3))
    total = row_tree(acc, T)
    sigma2 = ieee.div_rn(total, N * 1.0)
    rstd = ieee.rsqrt(ieee.add_rn(sigma2, eps))
    if STATS:
        tl.store(ST + row, rstd)
    if HAS_S:
        s = tl.load(S).to(tl.bfloat16).to(tl.float32)
    for j in tl.static_range(J):
        idx = 4 * (t[:, None] + T * j) + i4[None, :]
        m = idx < N
        v = tl.load(xrow + idx, mask=m, other=0.0).to(tl.float32)
        w = 1.0 + tl.load(W + idx, mask=m, other=0.0).to(tl.float32)
        y = ieee.mul_rn(w, ieee.mul_rn(rstd, v)).to(tl.bfloat16)
        if HAS_S:
            y = ieee.mul_rn(y.to(tl.float32), s).to(tl.bfloat16)
        tl.store(yrow + idx, y, mask=m)


_BLOCK_RMS_NORM = FastKernel(_block_rms_norm_kernel, "ppppp iif", num_warps=4)


# The order torch's fp32 F.rms_norm sums a row's squares in, which the fused norm chains reproduce. Each thread
# of a row sums val * val over its 4-wide fp32 vectors (vectors t, t + T, ...) in order, then the threads are
# combined by kernels/rms_norm.row_tree. T, the threads per row:
#   VLN    torch <= 2.14, vectorized_layer_norm: 128 at every width.
#   QUACK  torch >= 2.15, the vendored QuACK RMSNorm (torch/_vendor/quack/rmsnorm_config._for_hopper_fwd): by
#          width, 8 up to 64, 16 up to 128, 32 up to 3072; wider rows reduce across warps through shared memory,
#          which no kernel here reproduces (None: those widths take the reference).
# torch_order() finds the running torch's order once per process by running both against F.rms_norm.
VLN, QUACK = "vectorized_layer_norm", "quack"
_QUACK_THREADS = ((64, 8), (128, 16), (3072, 32))
_ORDER: list = []


def row_threads(n: int, order: str | None) -> int | None:
    """Threads per row T of ``order`` at row width ``n`` (None where no kernel here follows it)."""
    if order == VLN:
        return 128
    if order == QUACK:
        for limit, t in _QUACK_THREADS:
            if n <= limit:
                return t
    return None


def torch_order(device: torch.device | None = None) -> str | None:
    """The running torch's F.rms_norm order (VLN or QUACK), or None if neither is bitwise equal to it (the
    fused norm chains then serve their references). Runs both candidates once per process, at widths 3072
    (the backbone) and 128 (the attention heads), on ``device`` (default: the current CUDA device)."""
    if not _ORDER:
        # real CUDA tensors even when called under a dispatch mode (the pipeline configures inside TRT-LLM's
        # MetaInitMode, which would make these meta tensors)
        from torch.utils._python_dispatch import _disable_current_modes

        with _disable_current_modes():
            _ORDER.append(_find_order(device))
    return _ORDER[0]


def _find_order(device: torch.device | None) -> str | None:
    from ..ops.norms import block_rms_norm_ref

    dev = device if device is not None and device.type == "cuda" else torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    cases = []
    for n in (3072, 128):
        x = (torch.randn(1031, n, generator=g, device=dev) * 3).bfloat16()
        w = (torch.randn(n, generator=g, device=dev) * 0.1).bfloat16()
        s = torch.tensor(1.25, device=dev).bfloat16()
        cases.append((x, w, s, block_rms_norm_ref(x, w, s)))
    found = None
    for order in (QUACK, VLN):
        if all(torch.equal(block_rms_norm(x, w, s, threads=row_threads(x.shape[-1], order)), ref)
               for x, w, s, ref in cases):
            found = order
            break
    return found


def block_rms_norm(x: torch.Tensor, weight: torch.Tensor, s: torch.Tensor | None, eps: float = 1e-6, *,
                   threads: int | None = None, fma: bool = True,
                   stats: torch.Tensor | None = None) -> torch.Tensor:
    """x [..., N] bf16 -> bf16; weight [N] (zero-centred); s a 0-dim scale or None. ``threads``: the reduction's
    threads per row, by default torch's (:func:`torch_order`); where no kernel order matches torch's, the
    reference chain runs (and stats cannot be returned)."""
    if threads is None:
        threads = row_threads(x.shape[-1], torch_order(x.device))
        if threads is None:
            if stats is not None:
                raise RuntimeError("block_rms_norm: no kernel reduction order matches torch's F.rms_norm here")
            out = torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), weight=1 + weight.float(),
                                               eps=eps).to(x.dtype)
            return out if s is None else out * s
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    out = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
    if x2.shape[0]:
        _BLOCK_RMS_NORM(
            (x2.shape[0],),
            (x2, w, s if s is not None else w, out, stats if stats is not None else out, x2.stride(0),
             out.stride(0), eps),
            (n, threads, triton.cdiv(n, 4 * threads), fma, s is not None, stats is not None))
    return out.view(x.shape)


@triton.jit
def _expert_norm_input(X, D, XO, xbase, base, e, m, ADD: tl.constexpr, STORE: tl.constexpr):
    # the row the norm reads: x, or bf16(x + d) (torch's bf16 add: fp32 opmath, one IEEE rounding)
    x = tl.load(X + xbase + e, mask=m, other=0.0)
    if ADD:
        d = tl.load(D + base + e, mask=m, other=0.0)
        x = ieee.add_rn(x.to(tl.float32), d.to(tl.float32)).to(tl.bfloat16)
        if STORE:
            tl.store(XO + base + e, x, mask=m)
    return x.to(tl.float32)


@triton.jit(do_not_specialize=["SX", "NA", "SA", "SB", "ND", "SAUX"])
def _expert_norm_kernel(X, AUX, Y, ST, D, XO, M, SX, NA, SA, SB, ND, SAUX, factor, eps, N: tl.constexpr,
                        ROWS: tl.constexpr, BW: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
                        MODE: tl.constexpr, HALVING: tl.constexpr, STATS: tl.constexpr, ADD: tl.constexpr,
                        SEG: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rmask = rows[:, None, None] < M
    base = rows[:, None, None] * N
    if SEG:
        # segment row map: output rows [0, NA) read input rows SA + r, rows [NA, NA + ND) read zeros (their
        # loads masked: other=0.0), the others SB + r - NA - ND
        src = tl.where(rows < NA, rows + SA, rows - NA - ND + SB)
        xbase = src[:, None, None] * SX
        lmask = rmask & ((rows < NA) | (rows >= NA + ND))[:, None, None]
    else:
        xbase = base
        lmask = rmask
    lane = tl.arange(0, BW)
    vi = tl.arange(0, V)
    acc = tl.zeros([ROWS, BW, V], dtype=tl.float32)
    # lane l reads vectors l, l + BW, ...; one accumulator per vector slot
    for k in tl.static_range(K):
        e = V * (lane[None, :, None] + BW * k) + vi[None, None, :]
        x = _expert_norm_input(X, D, XO, xbase, base, e, lmask & (e < N), ADD, True)
        sq = ieee.mul_rn(x, x).to(tl.bfloat16).to(tl.float32)   # x ** 2 in bf16
        acc = ieee.add_rn(acc, sq)
    # combine the slots in order: ((a0 + a1) + a2) + ...
    if V == 1:
        r = tl.reshape(acc, [ROWS, BW])
    elif V == 2:
        c0, c1 = tl.split(acc)
        r = c0 + c1
    elif V == 4:
        a, b = tl.split(tl.reshape(acc, [ROWS, BW, 2, 2]))   # a: slots 0, 2; b: slots 1, 3
        c0, c2 = tl.split(a)
        c1, c3 = tl.split(b)
        r = ((c0 + c1) + c2) + c3
    else:   # V == 8; slot = 4p + 2q + s
        a, b = tl.split(tl.reshape(acc, [ROWS, BW, 2, 2, 2]))   # s = 0 / 1
        a0, a1 = tl.split(a)                                   # q = 0 / 1
        b0, b1 = tl.split(b)
        c0, c4 = tl.split(a0)
        c2, c6 = tl.split(a1)
        c1, c5 = tl.split(b0)
        c3, c7 = tl.split(b1)
        r = ((((((c0 + c1) + c2) + c3) + c4) + c5) + c6) + c7
    # shared-memory halving down to one warp: lane l += lane l + offset
    if BW >= 512:
        r = tl.sum(tl.reshape(r, [ROWS, 2, 256]), axis=1)
    if BW >= 256:
        r = tl.sum(tl.reshape(r, [ROWS, 2, 128]), axis=1)
    if BW >= 128:
        r = tl.sum(tl.reshape(r, [ROWS, 2, 64]), axis=1)
    if BW >= 64:
        r = tl.sum(tl.reshape(r, [ROWS, 2, 32]), axis=1)
    if HALVING:
        # warp shuffle-down with offsets 16, 8, .., 1: lane l += lane l + offset
        r = tl.sum(tl.reshape(r, [ROWS, 2, 16]), axis=1)
        r = tl.sum(tl.reshape(r, [ROWS, 2, 8]), axis=1)
        r = tl.sum(tl.reshape(r, [ROWS, 2, 4]), axis=1)
        r = tl.sum(tl.reshape(r, [ROWS, 2, 2]), axis=1)
        r = tl.sum(tl.reshape(r, [ROWS, 2, 1]), axis=1)
    else:
        # warp shuffle-down with offsets 1, 2, .., 16: adjacent pairs
        r = tl.sum(tl.reshape(r, [ROWS, 16, 2]), axis=2)
        r = tl.sum(tl.reshape(r, [ROWS, 8, 2]), axis=2)
        r = tl.sum(tl.reshape(r, [ROWS, 4, 2]), axis=2)
        r = tl.sum(tl.reshape(r, [ROWS, 2, 2]), axis=2)
        r = tl.sum(tl.reshape(r, [ROWS, 1, 2]), axis=2)
    total = tl.reshape(r, [ROWS])
    mean = ieee.mul_rn(total, factor)                     # MeanOps.project: sum * factor
    if STATS:
        srows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        tl.store(ST + srows, mean, mask=srows < M)
    rstd = ieee.rsqrt(ieee.add_rn(mean, eps))[:, None, None]
    for k in tl.static_range(K):
        e = V * (lane[None, :, None] + BW * k) + vi[None, None, :]
        m = rmask & (e < N)
        x = _expert_norm_input(X, D, XO, xbase, base, e, lmask & (e < N), ADD, False)   # recomputed, not read back
        rn = ieee.mul_rn(x, rstd).to(tl.bfloat16)
        if MODE == 1:     # AdaLN: (1 + scale.float()) * rn; the scale's rows SAUX apart (a strided slice read in place)
            sc = 1.0 + tl.load(AUX + rows[:, None, None] * SAUX + e, mask=m, other=0.0).to(tl.float32)
            out = ieee.mul_rn(sc, rn.to(tl.float32)).to(tl.bfloat16)
        elif MODE == 2:   # tap scale: rn * w
            w = tl.load(AUX + e, mask=e < N, other=0.0).to(tl.float32)
            out = ieee.mul_rn(rn.to(tl.float32), w).to(tl.bfloat16)
        else:
            out = rn
        tl.store(Y + base + e, out, mask=m)


_EXPERT_NORM = FastKernel(_expert_norm_kernel, "pppppp iiiiiii ff", num_warps=4)
# tap_norm_frames' launch under PRAXIS_EXPERT_NORM_TUNING (idea 210): one row per program, 2 warps. Each row's
# reduction is the same (BW, V, K) tree in either config (ROWS / num_warps only stack rows and lay lanes out),
# so the bits are main's; experiments/czeo/eg_expert_gemm/stage0c.py: exact at every served shape, 17-33% faster.
_EXPERT_NORM_W2 = FastKernel(_expert_norm_kernel, "pppppp iiiiiii ff", num_warps=2)
_TAP_TUNED = (1, _EXPERT_NORM_W2)   # (rows_per, kernel)


# torch's reduce kernel (Reduce.cuh): input_vec_size of a 16-bit input, max threads per block
INPUT_VEC = 8          # 16-byte vectors of a 16-bit input (probe: experiments/czeo/norm_order_probe.py)
WARP_HALVING = True    # block_x_reduce's shuffle offsets 16, 8, .., 1 (True) or 1, 2, .., 16 (False)
_MAX_THREADS = 512


def _last_pow2(n: int) -> int:
    return 1 << (max(n, 1).bit_length() - 1)


def expert_geometry(rows: int, n: int, vec: int | None = None) -> tuple[int, int, int] | None:
    """(BW, V, K) of torch's mean over the last dim of a contiguous [rows, n] 16-bit tensor, as
    setReduceConfig picks it; None where it would split one row over several warps or blocks."""
    vec = INPUT_VEC if vec is None else vec
    v = vec if (n > 128 and n % vec == 0) else 1
    dim0 = n // v
    d0 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    bw = min(d0, 32)
    bh = min(d1, _MAX_THREADS // bw)
    bw = min(d0, _MAX_THREADS // bh)
    values_per_thread = -(-n // bw)
    if bw < 32 or values_per_thread >= min(bh * 16, 256) or (v == 1 and n > 4 * bw):
        return None
    return bw, v, -(-dim0 // bw)


def _mean_factor(rows: int, n: int) -> float:
    # torch's mean_kernel_impl: factor = float(num_output_elements) / numel, in float32
    return float(np.float32(rows) / np.float32(rows * n))


def expert_norm(x: torch.Tensor, aux: torch.Tensor | None = None, mode: int = 0, eps: float = 1e-4, *,
                vec: int | None = None, halving: bool | None = None,
                stats: torch.Tensor | None = None) -> torch.Tensor | None:
    """mode 0: rms_norm(x); 1: AdaLN with per-element scale aux (x's shape); 2: tap scale aux [N].
    None when torch's reduction order for this shape is not one the kernel reproduces."""
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    rows = x2.shape[0]
    geo = expert_geometry(rows, n, vec)
    if geo is None or rows == 0:
        return None
    bw, v, k = geo
    saux = n
    if mode == 1:
        aux, saux = _row_strided(aux, n)
    elif mode == 2 and not aux.is_contiguous():
        aux = aux.contiguous()
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    _launch_expert_norm(x2, aux, out, rows, n, geo, mode, eps, halving=halving, stats=stats, saux=saux)
    return out.view(x.shape)


def _row_strided(t: torch.Tensor, n: int) -> tuple[torch.Tensor, int]:
    """``t`` as [rows, n] rows with unit inner stride read in place (a column slice of a wider row-major tensor,
    e.g. the action expert's concatenated AdaLN scales) and its row stride; a contiguous copy otherwise."""
    t2 = t.reshape(-1, n)
    if t2.stride(-1) == 1 and (t2.shape[0] <= 1 or t2.stride(0) >= n):
        return t2, (t2.stride(0) if t2.shape[0] > 1 else n)
    t2 = t2.contiguous()
    return t2, n


def _launch_expert_norm(x, aux, out, rows, n, geo, mode, eps, *, halving=None, stats=None, delta=None,
                        x_out=None, seg: tuple[int, int, int, int] | None = None, saux: int | None = None,
                        launch: tuple | None = None, factor_rows: int | None = None) -> None:
    """One _expert_norm_kernel launch over ``rows`` output rows of ``out`` [rows, n] (contiguous).
    delta / x_out: the residual add (x_out = bf16(x + delta), both [rows, n] contiguous, the norm of x_out);
    seg = (row stride, NA, SA, SB[, ND]): input row r < NA is x's row SA + r, rows [NA, NA + ND) are zero
    rows (ND 0 when not given), the others x's row SB + r - NA - ND. saux: mode 1's scale row stride (default n).
    launch: (rows_per, FastKernel) in place of main's (rows per program from the geometry, 4 warps).
    factor_rows: the row count whose mean factor the launch uses (``rows`` when None; a compact launch of some
    of a window's rows passes the window's)."""
    bw, v, k = geo
    if launch is None:
        rows_per, kern = max(1, min(1024 // (bw * v), triton.next_power_of_2(rows))), _EXPERT_NORM
    else:
        rows_per, kern = launch
    add = delta is not None
    sx, na, sa, sb, nd = (tuple(seg) + (0,))[:5] if seg is not None else (n, 0, 0, 0, 0)
    kern(
        (triton.cdiv(rows, rows_per),),
        (x, aux if aux is not None else x, out, stats if stats is not None else out,
         delta if add else x, x_out if add else out, rows, sx, na, sa, sb, nd, n if saux is None else saux,
         _mean_factor(rows if factor_rows is None else factor_rows, n), eps),
        (n, rows_per, bw, v, k, mode, WARP_HALVING if halving is None else halving, stats is not None, add,
         seg is not None))


def adaln_residual_norm(x: torch.Tensor, delta: torch.Tensor, scale: torch.Tensor,
                        eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(x_new, h) with x_new = bf16(x + delta) (torch's bf16 add) and h = AdaLN(x_new, scale) as
    expert_norm mode 1 computes it, in one launch; x, delta, scale of one shape. None where expert_norm
    would return None."""
    n = x.shape[-1]
    rows = x.numel() // n if n else 0
    geo = expert_geometry(rows, n)
    if geo is None or rows == 0:
        return None
    x2, d2 = (t.reshape(-1, n) for t in (x, delta))
    x2, d2 = (t if t.is_contiguous() else t.contiguous() for t in (x2, d2))
    s2, saux = _row_strided(scale, n)
    x_new = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    _launch_expert_norm(x2, s2, out, rows, n, geo, 1, eps, delta=d2, x_out=x_new, saux=saux)
    return x_new.view(x.shape), out.view(x.shape)


def tap_norm_frames(tap: torch.Tensor, weight: torch.Tensor, num_global: int, n_noised: int, n_clean: int,
                    eps: float = 1e-4, *, n_dead: int = 0, compact: bool = False) -> torch.Tensor | None:
    """expert_norm mode 2 (tap scale) of the frame rows of ``tap`` [1, S, N] in the expert order
    ``[clean | noised]`` (rows num_global + n_noised .. + n_clean, then num_global .. + n_noised), read in
    place through a two-segment row map: [1, n_clean + n_noised, N]. None where expert_norm would be.

    ``n_dead`` (idea 148, the encoder's live window ``[global | noised rows n_dead.. | clean]``): output rows
    [n_clean, n_clean + n_dead) are a zero segment (masked loads: mean 0, rn 0 * rstd = 0, out exactly 0),
    the live noised rows after it. The launch keeps the whole row count n_clean + n_noised, so the
    reduction geometry and the mean factor are the whole window's.

    ``compact`` (idea 216, PRAXIS_EXPERT_LIVE_KV): without the zero segment, ``[1, n_clean + live, N]``
    (``[clean | live noised]``): the same kernel, launch config, row map and per-row math, with the whole
    window's reduction geometry and mean factor, so each row is bitwise the full form's row."""
    n = tap.shape[-1]
    rows = n_clean + n_noised
    geo = expert_geometry(rows, n)
    if (geo is None or rows == 0 or tap.dim() != 3 or tap.shape[0] != 1 or tap.stride(-1) != 1
            or not 0 <= n_dead <= n_noised):
        return None
    w = weight if weight.is_contiguous() else weight.contiguous()
    live = n_noised - n_dead
    launch = _TAP_TUNED if praxis_settings.PRAXIS_EXPERT_NORM_TUNING else None
    if compact:
        rows_c = n_clean + live
        if rows_c == 0:
            return None
        if launch is None:   # main's rows per program, from the whole window's row count
            bw, v, _ = geo
            launch = (max(1, min(1024 // (bw * v), triton.next_power_of_2(rows))), _EXPERT_NORM)
        out = torch.empty((rows_c, n), dtype=tap.dtype, device=tap.device)
        _launch_expert_norm(tap, w, out, rows_c, n, geo, 2, eps,
                            seg=(tap.stride(-2), n_clean, num_global + live, num_global, 0),
                            launch=launch, factor_rows=rows)
        return out.view(1, rows_c, n)
    out = torch.empty((rows, n), dtype=tap.dtype, device=tap.device)
    _launch_expert_norm(tap, w, out, rows, n, geo, 2, eps,
                        seg=(tap.stride(-2), n_clean, num_global + live, num_global, n_dead),
                        launch=_TAP_TUNED if praxis_settings.PRAXIS_EXPERT_NORM_TUNING else None)
    return out.view(1, rows, n)
