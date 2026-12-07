# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The indexer's head-weight projection (bf16 `[M, 5120] x [32, 5120]^T`) at decode row counts, where cuBLAS picks a
slow small-N kernel on SM120: `bf16_small_n_gemv` (CUDA-core GEMV, M 1..8, ``kernels/linear/small_n_gemv.py``) and
`bf16_splitk_linear` (Triton split-K tensor-core GEMM, M 9..16, ``kernels/linear/bf16_splitk.py``). Both are
`F.linear`'s math (FP32 accumulation, one bf16 rounding) summed in another order.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.linear import bf16_splitk as _bs
from ...kernels.linear import small_n_gemv as _gemv


def _reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with true_fp32_matmul():
        return (x.float() @ weight.float().t()).to(torch.bfloat16)


def _assert_operands(x: torch.Tensor, weight: torch.Tensor) -> None:
    assert x.dtype == weight.dtype == torch.bfloat16 and x.dim() == weight.dim() == 2
    assert weight.is_contiguous(), "the kernel reads the weight as dense rows"


class Bf16SmallNGemv(OpWrapper):
    """`y = x @ W.T` bf16 `[M, N]`, M 1..8, small N (<= 128); `x` bf16 `[M, K]` with unit column stride and 16-byte
    aligned rows, `weight` bf16 `[N, K]` contiguous, K a multiple of 256."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {m} row(s): the index head weights [32, 5120] (all 32 index heads)",
            spec=dict(m=m),
        )
        for m in (1, 2, 5, 8)
    )
    note = "Band: an FP32 sum of exact bf16 products in another order, one bf16 rounding."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _gemv.small_n_gemv(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """FP32 product rounded once to bf16."""
        return _reference(x, weight)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        _assert_operands(x, weight)
        assert 1 <= x.shape[0] <= _gemv.MAX_ROWS and x.stride(1) == 1, (
            "1..8 rows, unit column stride"
        )
        assert x.shape[1] % 256 == 0, "K in whole 256-column k-steps (the kernel does not mask K)"


class Bf16SplitkLinear(OpWrapper):
    """`y = x @ W.T` bf16 `[M, N]`, M 9..16, at the tuned (N, K) (the index head weights, 32 x 5120); `x` bf16
    `[M, K]` contiguous, `weight` bf16 `[N, K]` contiguous."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {m} rows: the index head weights [32, 5120] (20 splits, folded reduce)",
            spec=dict(m=m),
        )
        for m in (9, 12, 16)
    )
    note = "As `bf16_small_n_gemv`."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _bs.linear_bf16_smallm(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """FP32 product rounded once to bf16."""
        return _reference(x, weight)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        _assert_operands(x, weight)
        assert x.is_contiguous(), "the kernel reads x with row stride K"
        assert _bs.served(x.shape[0], weight.shape[0], x.shape[1]), "a tuned (N, K) at 1..16 rows"


bf16_small_n_gemv = Bf16SmallNGemv()
bf16_splitk_linear = Bf16SplitkLinear()
