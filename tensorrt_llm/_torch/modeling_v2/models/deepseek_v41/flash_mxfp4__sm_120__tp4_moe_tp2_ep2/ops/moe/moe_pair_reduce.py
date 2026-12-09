# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-token sum of the routed experts' FP32 pick rows (``czie_moe_decode``) plus the shared expert's FP32
partial (``shared_tp_mx``), rounded once to bf16: the MoE layer's partial sum at 9..128 rows (one Triton launch,
``kernels/moe/czie_persist._pair_reduce_kernel``, ported from cz-inference-engine)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.czie_persist import pair_reduce

_GEOMETRY = dict(hidden=5120, top_k=6)


class MoePairReduce(OpWrapper):
    """bf16 `[T, H]`: `y[t] = ((((0 + rows[p_1]) + rows[p_2]) + ...) + add[t])` in fp32, `p_1 < p_2 < ...` the sorted
    positions `pos[t * top_k + k]` of token t's local picks (`-1`: not local, skipped), one round to bf16 at the end.
    `pos` int32 `[T * top_k]`, `rows` fp32 `[>= max(pos) + 1, H]`, `add` fp32 `[T, H]`. A fixed summation order and no
    atomics: the result is bitwise the reference."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="9 rows: the smallest step on the 9..128 path", spec=dict(t=9, **_GEOMETRY)),
        Cell(why="128 rows: the largest step on the 9..128 path", spec=dict(t=128, **_GEOMETRY)),
    )

    def __call__(
        self, pos: torch.Tensor, rows: torch.Tensor, add: torch.Tensor, top_k: int
    ) -> torch.Tensor:
        return pair_reduce(pos, rows, add, top_k)

    def reference(
        self, pos: torch.Tensor, rows: torch.Tensor, add: torch.Tensor, top_k: int
    ) -> torch.Tensor:
        """fp32 adds in the kernel's order (increasing sorted position), then one RNE to bf16."""
        t, d = add.shape
        p = pos.view(t, top_k).long()
        p = torch.where(p >= 0, p, torch.full_like(p, 1 << 30)).sort(dim=1).values
        acc = torch.zeros(t, d, dtype=torch.float32, device=add.device)
        for k in range(top_k):
            live = p[:, k] < (1 << 30)
            acc[live] = acc[live] + rows[p[live, k]]
        return (acc + add).to(torch.bfloat16)

    def is_valid(
        self, pos: torch.Tensor, rows: torch.Tensor, add: torch.Tensor, top_k: int
    ) -> None:
        # The kernel reads top_k positions per token and the rows they name without bounds checks.
        assert pos.dtype == torch.int32 and pos.numel() == add.shape[0] * top_k
        assert int(pos.max()) < rows.shape[0] and rows.is_contiguous() and add.is_contiguous()


moe_pair_reduce = MoePairReduce()
