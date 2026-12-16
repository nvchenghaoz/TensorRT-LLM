"""Triton GEMMs for the DiT's dense projections, ``x @ W^T`` with ``W [N, K]`` as F.linear reads it.

Premise (stage 0 of idea 94, experiments/czeo/gemm_exact_probe.py): cuBLAS's non-split-K nvjet
kernels on SM120 run the ascending mma.sync m16n8k16 chain over K with an fp32 accumulator, which
tl.dot with BLOCK_K a multiple of 16, ascending K and no split-K also runs, so the outputs are bitwise
equal. The kernels here never split K.

  gemm          out = bf16(acc)                                    (plain, the stage-0 probe)
  swiglu_gemm   two accumulators over the a and b rows of one N tile (x read once), epilogue
                silu_mul2's rounding: a, b -> bf16; s = bf16(div_rn(f, 1 + expf(-f))), f = f32(a);
                out = bf16(f32(s) * f32(b))

Dtypes and rounding points (the reference: bf16 F.linear twice, F.silu in fp32 opmath, bf16 mul):
bf16 operands, fp32 mma accumulation, the GEMM outputs rounded to bf16 (as F.linear stores them),
silu in fp32 with IEEE non-FTZ division (inline div.rn.f32, not libdevice's FTZ div_rn) and plain
fp32 add / mul (non-FTZ), the silu rounded to bf16, the product in fp32 rounded to bf16. expf is
libdevice's accurate __nv_expf; Triton links it in FTZ mode, which differs from torch's expf only
where exp(-f) is subnormal, and there 1 + exp(-f) rounds to 1 either way (the epilogue is checked
bitwise over every finite bf16 gate, check_praxis case a).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra import libdevice as _libdevice
except ImportError:   # older Triton
    from triton.language.extra.cuda import libdevice as _libdevice


@triton.jit
def _div_rn(a, b):
    """IEEE round-to-nearest fp32 division, no flush to zero (torch's '/' in fp32 opmath)."""
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _silu_mul(acc_a, acc_b, out_dtype: tl.constexpr):
    g = acc_a.to(tl.bfloat16).to(tl.float32)
    u = acc_b.to(tl.bfloat16).to(tl.float32)
    s = _div_rn(g, 1.0 + _libdevice.exp(-g)).to(tl.bfloat16)
    return (s.to(tl.float32) * u).to(out_dtype)


@triton.jit
def _tile(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = N // BLOCK_N
    width = GROUP_M * num_n
    group = pid // width
    first_m = group * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % gsize
    pid_n = (pid % width) // gsize
    return pid_m, pid_n


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, out_ptr, M, N, K, stride_x, stride_w, stride_o,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.where(offs_m < M, offs_m, 0).to(tl.int64)     # clamp: unmasked loads, masked store
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = x_ptr + rows[:, None] * stride_x + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * stride_w + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_o + offs_n[None, :]
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(offs_m < M)[:, None])


@triton.jit
def _swiglu_gemm_kernel(x_ptr, wa_ptr, wb_ptr, out_ptr, M, N, K, stride_x, stride_w, stride_o,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                        GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = x_ptr + rows[:, None] * stride_x + offs_k[None, :]
    w_off = offs_n[None, :].to(tl.int64) * stride_w + offs_k[:, None]
    wa_ptrs = wa_ptr + w_off
    wb_ptrs = wb_ptr + w_off
    acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        wa = tl.load(wa_ptrs)
        wb = tl.load(wb_ptrs)
        acc_a = tl.dot(a, wa, acc_a)
        acc_b = tl.dot(a, wb, acc_b)
        a_ptrs += BLOCK_K
        wa_ptrs += BLOCK_K
        wb_ptrs += BLOCK_K
    y = _silu_mul(acc_a, acc_b, out_ptr.dtype.element_ty)
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_o + offs_n[None, :]
    tl.store(o_ptrs, y, mask=(offs_m < M)[:, None])


@triton.jit
def _gemm_tma_kernel(a_desc, b_desc, out_ptr, M, N, K, stride_o,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                     GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = a_desc.load([off_m, k])
        b = b_desc.load([off_n, k])
        acc = tl.dot(a, b.T, acc)
    offs_m = off_m + tl.arange(0, BLOCK_M)
    offs_n = off_n + tl.arange(0, BLOCK_N)
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_o + offs_n[None, :]
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(offs_m < M)[:, None])


@triton.jit
def _swiglu_gemm_tma_kernel(a_desc, wa_desc, wb_desc, out_ptr, M, N, K, stride_o,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                            GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = a_desc.load([off_m, k])
        wa = wa_desc.load([off_n, k])
        wb = wb_desc.load([off_n, k])
        acc_a = tl.dot(a, wa.T, acc_a)
        acc_b = tl.dot(a, wb.T, acc_b)
    y = _silu_mul(acc_a, acc_b, out_ptr.dtype.element_ty)
    offs_m = off_m + tl.arange(0, BLOCK_M)
    offs_n = off_n + tl.arange(0, BLOCK_N)
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_o + offs_n[None, :]
    tl.store(o_ptrs, y, mask=(offs_m < M)[:, None])


def gemm_tma(x: Tensor, w: Tensor, cfg) -> Tensor:
    from triton.tools.tensor_descriptor import TensorDescriptor
    bm, bn, bk, gm, nw, ns = cfg
    x2 = _rows(x)
    M, K = x2.shape
    N = w.shape[0]
    assert N % bn == 0 and K % bk == 0
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    a_desc = TensorDescriptor.from_tensor(x2, [bm, bk])
    b_desc = TensorDescriptor.from_tensor(w, [bn, bk])
    grid = (triton.cdiv(M, bm) * (N // bn),)
    _gemm_tma_kernel[grid](a_desc, b_desc, out, M, N, K, out.stride(0),
                           BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw, num_stages=ns)
    return out.reshape(*x.shape[:-1], N)


def swiglu_gemm_tma(x: Tensor, wa: Tensor, wb: Tensor, cfg) -> Tensor:
    from triton.tools.tensor_descriptor import TensorDescriptor
    bm, bn, bk, gm, nw, ns = cfg
    x2 = _rows(x)
    M, K = x2.shape
    N = wa.shape[0]
    assert N % bn == 0 and K % bk == 0
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    a_desc = TensorDescriptor.from_tensor(x2, [bm, bk])
    wa_desc = TensorDescriptor.from_tensor(wa, [bn, bk])
    wb_desc = TensorDescriptor.from_tensor(wb, [bn, bk])
    grid = (triton.cdiv(M, bm) * (N // bn),)
    _swiglu_gemm_tma_kernel[grid](a_desc, wa_desc, wb_desc, out, M, N, K, out.stride(0),
                                  BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw,
                                  num_stages=ns)
    return out.reshape(*x.shape[:-1], N)


def _rows(x: Tensor) -> Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    return x2 if x2.stride(-1) == 1 else x2.contiguous()


def gemm(x: Tensor, w: Tensor, cfg) -> Tensor:
    """bf16(x @ w^T), x ``[..., K]``, w ``[N, K]`` contiguous; cfg (BM, BN, BK, GROUP_M, warps, stages)."""
    bm, bn, bk, gm, nw, ns = cfg
    x2 = _rows(x)
    M, K = x2.shape
    N = w.shape[0]
    assert N % bn == 0 and K % bk == 0 and w.stride(-1) == 1
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M:
        grid = (triton.cdiv(M, bm) * (N // bn),)
        _gemm_kernel[grid](x2, w, out, M, N, K, x2.stride(0), w.stride(0), out.stride(0),
                           BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw, num_stages=ns)
    return out.reshape(*x.shape[:-1], N)


def swiglu_gemm(x: Tensor, wa: Tensor, wb: Tensor, cfg) -> Tensor:
    """bf16(bf16(silu(bf16(x wa^T))) * bf16(x wb^T)) in one kernel."""
    bm, bn, bk, gm, nw, ns = cfg
    x2 = _rows(x)
    M, K = x2.shape
    N = wa.shape[0]
    assert N % bn == 0 and K % bk == 0 and wa.stride() == wb.stride() and wa.stride(-1) == 1
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M:
        grid = (triton.cdiv(M, bm) * (N // bn),)
        _swiglu_gemm_kernel[grid](x2, wa, wb, out, M, N, K, x2.stride(0), wa.stride(0), out.stride(0),
                                  BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw,
                                  num_stages=ns)
    return out.reshape(*x.shape[:-1], N)
