# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's one-shot Lamport all-reduce of a decode step's bf16 partial (at most 8 rows), the old SM120 stack's
``ops/comm/lamport``.

``allreduce_fusion_kernel_oneshot_lamport`` (``AllReduceStrategy.ONESHOT``): each rank reads every peer's bf16 row over
P2P once (Lamport flags, no barrier round) and sums them in FP32 in rank order with one rounding, so every rank holds
the same bits. ``early`` launches the kernel's PDL dependents right after its own wait while it still polls its peers
(``trigger_completion_at_end=False``); the dependents still wait for its completion before they read its output, so the
result is the same either way. On a PCIe group the explicit ONESHOT runs this kernel with the shared PCIe all-reduce
change (``allreduceOp.cpp``: custom one-/two-shot over P2P when asked for explicitly); without it the op falls back to
NCCL.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

LAMPORT_MAX_ROWS = 8


class LamportAllreduce(OpWrapper):
    """`(allreduce, x, early)` -> the sum of the bf16 partial `x` [rows, width] over the tensor-parallel group, by the
    engine `AllReduce` module built with `AllReduceStrategy.ONESHOT` (`engine_allreduce_create`); `early` releases the
    kernel's PDL dependents after its own wait."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="a c1 decode step's MoE output, [1, 5120] bf16, dependents released early",
            spec=dict(world=4, rows=1, width=5120, early=True),
        ),
        Cell(
            why="a c8 decode step's attention output, [8, 5120] bf16, released at completion",
            spec=dict(world=4, rows=8, width=5120, early=False),
        ),
    )
    note = """
    A collective: the reference needs the other ranks' inputs; the test attaches them as `allreduce.reference_inputs`
    (rank order), else the group is this rank alone. Band: the kernel sums in fp32 in rank order and rounds once to
    bf16.
    """

    def is_valid(self, allreduce, x: torch.Tensor, early: bool) -> bool:
        return x.dtype == torch.bfloat16 and 0 < x.shape[0] <= LAMPORT_MAX_ROWS

    def __call__(self, allreduce, x: torch.Tensor, early: bool) -> torch.Tensor:
        from tensorrt_llm._torch.distributed import AllReduceParams

        return allreduce(x, all_reduce_params=AllReduceParams(trigger_completion_at_end=not early))

    def reference(self, allreduce, x: torch.Tensor, early: bool) -> torch.Tensor:
        parts = getattr(allreduce, "reference_inputs", None) or [x]
        return sum(p.float() for p in parts).to(x.dtype)


lamport_allreduce = LamportAllreduce()
