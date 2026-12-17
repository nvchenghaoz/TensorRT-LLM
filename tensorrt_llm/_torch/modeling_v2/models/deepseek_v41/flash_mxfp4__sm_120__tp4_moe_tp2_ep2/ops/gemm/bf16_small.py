# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The indexer's head-weight projection (bf16 `[M, 5120] x [32, 5120]^T`), `bf16_small_n_linear`. At decode row counts
cuBLAS picks a slow small-N kernel on SM120, so the op picks its kernel by row count: the CUDA-core GEMV at 1..8 rows
with K a multiple of 1024 (``kernels/linear/small_n_gemv.py``), the Triton split-K tensor-core GEMM at 9..16 rows of a
tuned `(N, K)` (``kernels/linear/bf16_splitk.py``) and `F.linear` (cuBLAS) at every other row count. All three are
`F.linear`'s math (FP32 accumulation, one bf16 rounding) summed in another order.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.linear import bf16_splitk as _bs
from ...kernels.linear import small_n_gemv as _gemv


def _gemv_serves(m: int, k: int) -> bool:
    """1..8 rows in whole 1024-column k-steps (the GEMV does not mask K)."""
    return 1 <= m <= _gemv.MAX_ROWS and k % 1024 == 0


class Bf16SmallNLinear(OpWrapper):
    """`y = x @ W.T` bf16 `[M, N]` for a small-N weight; `x` bf16 `[M, K]` contiguous, `weight` bf16 `[N, K]`
    contiguous. The kernel by row count: the GEMV at 1..8 rows (K a multiple of 1024), the split-K GEMM at 9..16 rows
    of a tuned `(N, K)` (`bf16_splitk.served`), `F.linear` otherwise."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        *(
            Cell(
                why=f"tp4 decode, {m} row(s): the index head weights [32, 5120] (all 32 index heads), GEMV",
                spec=dict(m=m),
            )
            for m in (1, 2, 5, 8)
        ),
        *(
            Cell(
                why=f"tp4 decode, {m} rows: the index head weights, split-K GEMM (20 splits, folded reduce)",
                spec=dict(m=m),
            )
            for m in (9, 12, 16)
        ),
        Cell(why="tp4 decode, 17 rows: the index head weights, F.linear", spec=dict(m=17)),
        Cell(why="tp4 decode, 128 rows (the largest decode graph): F.linear", spec=dict(m=128)),
    )
    note = "Band: an FP32 sum of exact bf16 products in another order, one bf16 rounding."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        if _gemv_serves(m, k):
            return _gemv.small_n_gemv(x, weight)
        if _bs.served(m, weight.shape[0], k):
            return _bs.linear_bf16_smallm(x, weight)
        return F.linear(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """FP32 product rounded once to bf16."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        assert x.dtype == weight.dtype == torch.bfloat16 and x.dim() == weight.dim() == 2
        assert x.shape[1] == weight.shape[1], (
            "x and the weight share K: the kernels take K from x and walk the weight rows with it"
        )
        assert weight.is_contiguous(), "the kernels read the weight as dense rows"
        assert x.is_contiguous(), "the kernels read x with row stride K"


bf16_small_n_linear = Bf16SmallNLinear()
