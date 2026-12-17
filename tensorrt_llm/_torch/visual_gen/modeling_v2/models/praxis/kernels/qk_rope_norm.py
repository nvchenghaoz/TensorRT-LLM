"""Fused rotary embedding + zero-centred fp32 RMSNorm of GatedAttention's q and k (op `praxis.qk_rope_norm`).

One launch per tensor (q, then k) replaces, per tensor, the reference chain
    heads() permute -> apply_rope: .float(), chunk, 4 muls, sub, add, stack, .to(bf16)
    -> Fp32RMSNorm: .float(), F.rms_norm (fp32), .to(bf16)
(about 12 kernels and ~68 B of HBM traffic per element) with one kernel that reads the projection
output (token-major, any token stride) once and writes the head-major [B, H, N, D] tensor FlexAttention
takes.

Numerics (bitwise equal to the reference; see experiments/czeo/qk_rope_norm_bench.py --mode check):
  * The kernel compiles with enable_fp_fusion=False, so no mul + add pair contracts into an FMA, and uses
    plain fp32 operators (round to nearest, no flush to zero: Triton links libdevice in FTZ mode, so its
    mul_rn / add_rn / rsqrt are avoided).
  * rotation: every product, the difference and the sum are separate fp32 ops, as torch's eager
    kernels do; the result is rounded to bf16 and widened back (the reference's .to / .float()).
  * RMS statistic, in the running torch's F.rms_norm order (kernels/rms_norm.torch_order). torch 2.14's
    vectorized_layer_norm_kernel sums squares per thread over its 4-element vector with an FMA chain (nvcc
    contracts `sigma2 + val * val`; here tl.fma), then combines threads by a warp shuffle tree (offsets
    16, 8, ..., 1); thread t holds channels 4t..4t+3. torch 2.15's QuACK RMSNorm runs D / 8 threads per
    row (16 at D = 128), thread t summing channels 4t..4t+3 then D/2 + 4t..D/2 + 4t+3 in one chain, then
    the lane tree (offsets 8, ..., 1). This kernel computes the same chain and the same tree, divides by D (div.rn; D is a power of two, so
    exact), adds eps and takes rsqrt.approx.f32, the instruction torch's rsqrtf compiles to (its input
    is >= eps, a normal number).
  * output: (1 + w) in fp32, then gamma * (rstd * y), two fp32 muls, rounded to bf16.
  Valid for head_dim a power of two in [16, 128] (at most one 4-vector per thread of torch's 128-thread
  block); other shapes take the reference.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..runtime import ops

from ..ops.rope import qk_rope_norm_ref
from .launch import FastKernel


@triton.jit
def _div_rn(a, b):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _rsqrt(a):
    return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=r,r", [a], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _fold(a, R: tl.constexpr, W: tl.constexpr):
    """[R, W] -> [R, W // 2]: a[i] + a[i + W // 2] (one shuffle-down step of torch's warp tree)."""
    a3 = tl.reshape(a, (R, 2, W // 2))
    lo, hi = tl.split(tl.permute(a3, (0, 2, 1)))
    return lo + hi


@triton.jit
def _sumsq4(y, R: tl.constexpr, G: tl.constexpr, FMA_CHAIN: tl.constexpr):
    """[R, G, 4] -> [R, G]: per 4-vector, s = ((y0^2 + y1^2) + y2^2) + y3^2 in torch's thread order."""
    y4 = tl.reshape(y, (R, G, 2, 2))
    ya, yb = tl.split(y4)          # ya: elements 0, 2; yb: elements 1, 3
    e0, e2 = tl.split(ya)
    e1, e3 = tl.split(yb)
    s = e0 * e0
    if FMA_CHAIN:
        s = tl.fma(e1, e1, s)
        s = tl.fma(e2, e2, s)
        s = tl.fma(e3, e3, s)
    else:
        s = s + e1 * e1
        s = s + e2 * e2
        s = s + e3 * e3
    return s


@triton.jit
def _sumsq4_acc(y, s, R: tl.constexpr, G: tl.constexpr, FMA_CHAIN: tl.constexpr):
    """[R, G, 4] -> [R, G]: s + y0^2 + y1^2 + y2^2 + y3^2 in order (the running sum continued)."""
    y4 = tl.reshape(y, (R, G, 2, 2))
    ya, yb = tl.split(y4)
    e0, e2 = tl.split(ya)
    e1, e3 = tl.split(yb)
    if FMA_CHAIN:
        s = tl.fma(e0, e0, s)
        s = tl.fma(e1, e1, s)
        s = tl.fma(e2, e2, s)
        s = tl.fma(e3, e3, s)
    else:
        s = s + e0 * e0
        s = s + e1 * e1
        s = s + e2 * e2
        s = s + e3 * e3
    return s


@triton.jit
def _rope_norm_body(x_ptr, tab_ptr, w_ptr, out_ptr, pid, b,
                    N, sx_b, sx_n, st_b, st_n, st_j, st_p, eps,
                    H: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
                    FMA_CHAIN: tl.constexpr, TOKEN_MAJOR: tl.constexpr, QUACK: tl.constexpr):
    HALF: tl.constexpr = D // 2
    G: tl.constexpr = HALF // 4
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)           # row = n * H + h (token-major input order)
    rmask = rows < N * H
    n = (rows // H).to(tl.int64)
    h = (rows % H).to(tl.int64)
    col = tl.arange(0, G)[:, None] * 4 + tl.arange(0, 4)[None, :]   # [G, 4] channel in the half
    m = rmask[:, None, None]

    xp = x_ptr + (b * sx_b + n * sx_n + h * D)[:, None, None] + col[None, :, :]
    x0 = tl.load(xp, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(xp + HALF, mask=m, other=0.0).to(tl.float32)
    tp = tab_ptr + (b * st_b + n * st_n)[:, None, None] + (col * st_j)[None, :, :]
    c = tl.load(tp, mask=m, other=0.0)
    s = tl.load(tp + st_p, mask=m, other=0.0)

    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    y0 = o0.to(tl.bfloat16).to(tl.float32)
    y1 = o1.to(tl.bfloat16).to(tl.float32)

    if QUACK:
        # torch 2.15's QuACK RMSNorm (D / 8 threads per row at D = 64, 128): thread t holds vector t of the low
        # half then vector t of the high half, one running sum; the lane tree below
        a = _sumsq4_acc(y1, _sumsq4(y0, BLOCK_R, G, FMA_CHAIN), BLOCK_R, G, FMA_CHAIN)
    else:
        # torch 2.14's vectorized_layer_norm: thread t < G holds channels of the low half, thread G + t the
        # high half, one vector each; their sum is the first step of the warp tree
        a = _sumsq4(y0, BLOCK_R, G, FMA_CHAIN) + _sumsq4(y1, BLOCK_R, G, FMA_CHAIN)
    if G >= 16:
        a = _fold(a, BLOCK_R, 16)
    if G >= 8:
        a = _fold(a, BLOCK_R, 8)
    if G >= 4:
        a = _fold(a, BLOCK_R, 4)
    if G >= 2:
        a = _fold(a, BLOCK_R, 2)
    tot = tl.reshape(a, (BLOCK_R,))
    mean = _div_rn(tot, tl.full((BLOCK_R,), D, tl.float32))
    rstd = _rsqrt(mean + eps)[:, None, None]

    w0 = (tl.load(w_ptr + col).to(tl.float32) + 1.0)[None, :, :]
    w1 = (tl.load(w_ptr + HALF + col).to(tl.float32) + 1.0)[None, :, :]
    out0 = w0 * (rstd * y0)
    out1 = w1 * (rstd * y1)
    if TOKEN_MAJOR:   # [B, N, H, D] storage (the [B, H, N, D] result as a head view of it)
        op = out_ptr + (b * N * H * D + n * H * D + h * D)[:, None, None] + col[None, :, :]
    else:             # [B, H, N, D] contiguous
        op = out_ptr + (b * H * N * D + h * N * D + n * D)[:, None, None] + col[None, :, :]
    tl.store(op, out0.to(out_ptr.dtype.element_ty), mask=m)
    tl.store(op + HALF, out1.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _rope_norm_kernel(x_ptr, tab_ptr, w_ptr, out_ptr,
                      N, sx_b, sx_n, st_b, st_n, st_j, st_p, eps,
                      H: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
                      FMA_CHAIN: tl.constexpr, TOKEN_MAJOR: tl.constexpr, QUACK: tl.constexpr):
    _rope_norm_body(x_ptr, tab_ptr, w_ptr, out_ptr, tl.program_id(0), tl.program_id(1).to(tl.int64),
                    N, sx_b, sx_n, st_b, st_n, st_j, st_p, eps, H, D, BLOCK_R, FMA_CHAIN, TOKEN_MAJOR, QUACK)


@triton.jit
def _qk_rope_norm_kernel(q_ptr, k_ptr, tab_ptr, qw_ptr, kw_ptr, qo_ptr, ko_ptr,
                         N, sq_b, sq_n, sk_b, sk_n, st_b, st_n, st_j, st_p, eps, QBLOCKS,
                         HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
                         FMA_CHAIN: tl.constexpr, K_TOKEN_MAJOR: tl.constexpr, QUACK: tl.constexpr):
    """q and k in one grid: programs [0, QBLOCKS) run q's body, the rest k's (the same body)."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    if pid < QBLOCKS:
        _rope_norm_body(q_ptr, tab_ptr, qw_ptr, qo_ptr, pid, b, N, sq_b, sq_n, st_b, st_n, st_j, st_p, eps,
                        HQ, D, BLOCK_R, FMA_CHAIN, False, QUACK)
    else:
        _rope_norm_body(k_ptr, tab_ptr, kw_ptr, ko_ptr, pid - QBLOCKS, b, N, sk_b, sk_n, st_b, st_n, st_j,
                        st_p, eps, HK, D, BLOCK_R, FMA_CHAIN, K_TOKEN_MAJOR, QUACK)


BLOCK_R = 32
FMA_CHAIN = True
_ROPE_NORM = FastKernel(_rope_norm_kernel, "pppp iiiiiii f", num_warps=4, enable_fp_fusion=False)
_QK_ROPE_NORM = FastKernel(_qk_rope_norm_kernel, "ppppppp iiiiiiiii f i", num_warps=4, enable_fp_fusion=False)
# One launch for q and k (step 2 of idea 100; bitwise the two launches); False: the two per-tensor launches.
SINGLE_LAUNCH = [True]


def _out(x: Tensor, num_heads: int, head_dim: int, token_major: bool) -> Tensor:
    B, N, _ = x.shape
    if token_major:
        return torch.empty(B, N, num_heads, head_dim, dtype=x.dtype, device=x.device).transpose(1, 2)
    return torch.empty(B, num_heads, N, head_dim, dtype=x.dtype, device=x.device)


def rope_norm(x: Tensor, table: Tensor, weight: Tensor, eps: float, num_heads: int, head_dim: int,
              *, fma_chain: bool = FMA_CHAIN, out: Tensor | None = None, token_major: bool = False) -> Tensor:
    """One tensor: x ``[B, N, H * D]`` (channel stride 1) -> ``[B, H, N, D]``: contiguous, or with
    ``token_major`` the head view of a contiguous ``[B, N, H, D]`` buffer (the same values)."""
    B, N, _ = x.shape
    if out is None:
        out = _out(x, num_heads, head_dim, token_major)
    st_b = 0 if table.shape[0] == 1 else table.stride(0)
    grid = (triton.cdiv(N * num_heads, BLOCK_R), B)
    _ROPE_NORM(grid, (x, table, weight, out, N, x.stride(0), x.stride(1),
                      st_b, table.stride(1), table.stride(2), table.stride(3), eps),
               (num_heads, head_dim, BLOCK_R, fma_chain, bool(token_major), _quack(head_dim)))
    return out


def qk_rope_norm_one_launch(q: Tensor, k: Tensor, table: Tensor, q_weight: Tensor, k_weight: Tensor, eps: float,
                            num_heads: int, num_kv_heads: int, head_dim: int, *, fma_chain: bool = FMA_CHAIN,
                            k_token_major: bool = False) -> tuple[Tensor, Tensor]:
    """:func:`rope_norm` of q and of k in one launch (bitwise the two launches' outputs)."""
    B, N, _ = q.shape
    qo = _out(q, num_heads, head_dim, False)
    ko = _out(k, num_kv_heads, head_dim, k_token_major)
    st_b = 0 if table.shape[0] == 1 else table.stride(0)
    qblocks = triton.cdiv(N * num_heads, BLOCK_R)
    grid = (qblocks + triton.cdiv(N * num_kv_heads, BLOCK_R), B)
    _QK_ROPE_NORM(grid, (q, k, table, q_weight, k_weight, qo, ko, N, q.stride(0), q.stride(1), k.stride(0),
                         k.stride(1), st_b, table.stride(1), table.stride(2), table.stride(3), eps, qblocks),
                  (num_heads, num_kv_heads, head_dim, BLOCK_R, fma_chain, bool(k_token_major), _quack(head_dim)))
    return qo, ko


def _quack(head_dim: int) -> bool:
    """Whether the norm follows torch 2.15's QuACK order (kernels/rms_norm.torch_order) at head_dim."""
    from .rms_norm import QUACK, torch_order

    return torch_order() == QUACK


def _order_ok(head_dim: int) -> bool:
    # torch 2.14 (VLN): every supported head_dim; torch 2.15 (QuACK): D / 8 threads per row, each thread one
    # vector of each half (head_dim 64, 128); else no order here matches torch's
    from .rms_norm import QUACK, VLN, row_threads, torch_order

    order = torch_order()
    return order == VLN or (order == QUACK and row_threads(head_dim, order) == head_dim // 8)


def supported(q: Tensor, k: Tensor, table: Tensor, head_dim: int) -> bool:
    return (q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16
            and table.dtype == torch.float32 and q.dim() == 3 and k.dim() == 3
            and q.stride(-1) == 1 and k.stride(-1) == 1
            and 16 <= head_dim <= 128 and head_dim & (head_dim - 1) == 0
            and table.dim() == 4 and table.shape[1] == q.shape[1] and table.shape[2] == head_dim // 2
            and table.shape[0] in (1, q.shape[0]) and _order_ok(head_dim))


@ops.implement("praxis.qk_rope_norm", "triton")
def qk_rope_norm_triton(q: Tensor, k: Tensor, table: Tensor, q_norm_weight: Tensor, k_norm_weight: Tensor,
                        eps: float, num_heads: int, num_kv_heads: int, head_dim: int, *,
                        k_token_major: bool = False) -> tuple[Tensor, Tensor]:
    if not supported(q, k, table, head_dim):
        return qk_rope_norm_ref(q, k, table, q_norm_weight, k_norm_weight, eps, num_heads, num_kv_heads, head_dim,
                                k_token_major=k_token_major)
    if SINGLE_LAUNCH[0] and q.shape[0] == k.shape[0] and q.shape[1] == k.shape[1]:
        return qk_rope_norm_one_launch(q, k, table, q_norm_weight, k_norm_weight, eps, num_heads, num_kv_heads,
                                       head_dim, k_token_major=k_token_major)
    return (rope_norm(q, table, q_norm_weight, eps, num_heads, head_dim),
            rope_norm(k, table, k_norm_weight, eps, num_kv_heads, head_dim, token_major=k_token_major))
