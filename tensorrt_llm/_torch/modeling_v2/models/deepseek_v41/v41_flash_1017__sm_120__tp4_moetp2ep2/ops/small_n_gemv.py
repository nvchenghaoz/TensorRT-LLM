# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-core BF16 GEMV for the small-N decode projections on SM120.

At decode M = 2..8 on SM120, cuBLAS runs a BF16 ``[M, K] x [N, K]^T`` with small N as a
one-warp-per-16-columns WMMA kernel that walks K serially (about 27-32 us at K = 5120 whatever N
is), and at M = 1 as a dot + reduce pair (about 5.5 us). This Triton kernel streams the weight once
with all M rows per program, accumulates in FP32 and rounds once to BF16: cuBLAS's math in another
summation order. It serves the indexer's head-weight projection (N = 32, K = 5120); measured 2.1%
of a c2 decode step.

``small_n_gemv_fits`` says whether a call is served; the caller keeps its path otherwise. Triton
compiles a kernel per specialization on its first launch, so ``warm`` runs every row count once
eagerly and a capture only launches what was warmed.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

MAX_ROWS = 8
# cuBLAS streams N >= 512 at K = 5120 as fast as this kernel; its slow WMMA pick is at small N.
MAX_N = 128
MAX_K = 16384

# (device, rows, n, k, x row stride) of the launches compiled so far.
_warmed: set[tuple[int, int, int, int, int]] = set()


@triton.jit
def _small_n_gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_wn,
    stride_ym,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k in tl.static_range(0, K, BLOCK_K):
        x = tl.load(x_ptrs + k, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs + k, mask=n_mask[:, None], other=0.0).to(tl.float32)
        acc += x[:, None, :] * w[None, :, :]
    out = tl.sum(acc, axis=2)
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@functools.lru_cache(maxsize=None)
def _sm120(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (12, 0)


def default_config(m: int, n: int, k: int) -> tuple[int, int, int]:
    """(BLOCK_N, BLOCK_K, num_warps) of an ``[m, k] x [n, k]^T`` GEMV, from a cold-L2 CUDA-graph
    sweep on RTX PRO 6000 at N = 32 / K = 5120 and N = 128 / K = 512, M = 1..8."""
    if k >= 4096:
        if m == 1:
            return 1, 256, 8
        if k % 1024 == 0:
            return 1, 1024, 4
    if k % 512 == 0:
        return 1, 512, 4
    return 1, 256, 4


def small_n_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` in ``x``'s dtype for ``x`` [M, K] (unit column stride) and a contiguous
    ``weight`` [N, K]."""
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, warps = default_config(m, n, k)
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _small_n_gemv_kernel[(triton.cdiv(n, block_n),)](
        x,
        weight,
        y,
        m,
        n,
        x.stride(0),
        weight.stride(0),
        y.stride(0),
        K=k,
        BLOCK_M=triton.next_power_of_2(m),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    if not torch.cuda.is_current_stream_capturing():
        _warmed.add((x.device.index, m, n, k, x.stride(0)))
    return y


def small_n_gemv_fits(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``small_n_gemv(x, weight)`` serves this call: BF16 operands on an SM120 GPU, 1..8
    rows, a small N, aligned operands, and (inside a CUDA-graph capture) a warmed launch."""
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1]:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.is_cuda
        and 1 <= m <= MAX_ROWS
        and n <= MAX_N
        and n % 2 == 0
        and k <= MAX_K
        and k % 256 == 0
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and _sm120(x.device.index)
        and (
            not torch.cuda.is_current_stream_capturing()
            or (x.device.index, m, n, k, x.stride(0)) in _warmed
        )
    )


def warm(weight: torch.Tensor) -> None:
    """Compile and launch every row count's GEMV of contiguous rows against ``weight`` eagerly."""
    k = weight.shape[1]
    for rows in range(1, MAX_ROWS + 1):
        x = torch.zeros((rows, k), dtype=weight.dtype, device=weight.device)
        if small_n_gemv_fits(x, weight):
            small_n_gemv(x, weight)
