# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE layer's tensor-parallel all-reduce at 1..128 decode rows, overlapped with the fused fc1 + fc2 kernel that
writes its input (``kernels/comm/moe_allreduce``, from the SM120 MoE kernel team's MOSCA kit): it starts on the SMs
the fused kernel leaves free and sends each 128-column block of the routed partial as soon as fc2 completes it."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.moe_allreduce import MAX_ROWS as MOE_ALLREDUCE_MAX_ROWS
from ...kernels.comm.moe_allreduce import MoeAllreduceWorkspace

__all__ = ["MOE_ALLREDUCE_MAX_ROWS", "MoeAllreduceWorkspace", "moe_allreduce"]


class MoeAllreduce(OpWrapper):
    """`(ws, y, add, sync)` -> bf16 `[M, H]`: `bf16(((p0 + p1) + p2) + p3)` in fp32 over the TP group of 4 (the same
    bits on every rank), `p_r = bf16(y_r + add_r)` (fp32 add, one rounding) this rank's routed partial `y` plus its
    shared-expert partial `add`, both bf16 `[M, H]`, 1 <= M <= 128. `y` is overwritten with `p_r`.

    Launched right behind the fused MoE kernel that writes `y` (`dsv4_fused_router_sm12x_moe`): it
    waits per 128-column block for that kernel's flags in `sync` (`fc12_fused.NB_FLG`, raised once per launch) and
    clears them. `ws` is the group's `MoeAllreduceWorkspace` (built at load)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="a c1 decode step: 1 row, 8 CTAs", spec=dict(world=4, rows=1, hidden=5120)),
        Cell(why="4 rows: the 20-CTA layout", spec=dict(world=4, rows=4, hidden=5120)),
        Cell(
            why="9 rows: the 40-CTA layout at an odd row count",
            spec=dict(world=4, rows=9, hidden=5120),
        ),
        Cell(why="128 rows: the largest decode step", spec=dict(world=4, rows=128, hidden=5120)),
    )
    note = """
    A collective: the reference needs the other ranks' inputs; the test attaches them as `ws.reference_inputs`
    (`[(y_r, add_r)]` in rank order, taken before the call: the op overwrites `y`), else the group is this rank alone.
    The kernel's sums are the reference's exactly (rank-order fp32, one rounding).
    """

    def is_valid(self, ws, y: torch.Tensor, add: torch.Tensor, sync: torch.Tensor) -> bool:
        return (
            y.dtype == add.dtype == torch.bfloat16
            and y.shape == add.shape
            and 0 < y.shape[0] <= MOE_ALLREDUCE_MAX_ROWS
            and y.shape[1] == ws.hidden
            and sync.dtype == torch.int32
        )

    def __call__(self, ws, y: torch.Tensor, add: torch.Tensor, sync: torch.Tensor) -> torch.Tensor:
        from ...kernels.moe.routed_decode import NB_FLG

        return ws.launch(y, add, sync.data_ptr() + NB_FLG * sync.element_size())

    def reference(self, ws, y: torch.Tensor, add: torch.Tensor, sync: torch.Tensor) -> torch.Tensor:
        parts = getattr(ws, "reference_inputs", None) or [(y, add)]
        acc = torch.zeros(y.shape, dtype=torch.float32, device=y.device)
        for yr, ar in parts:
            acc = acc + (yr.float() + ar.float()).to(torch.bfloat16).float()
        return acc.to(torch.bfloat16)


moe_allreduce = MoeAllreduce()
