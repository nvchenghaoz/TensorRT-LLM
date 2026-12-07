# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's router at 1..8 rows in one launch (``csrc/dsv4FusedRouter.cu``): the bf16 router GEMV
(384 experts x 5120, fp32 logits, the arithmetic of the engine's ``dsv3_router_gemm_op``) and the top-6
sqrt-softplus gate (``gate_forward``'s arithmetic) on the last CTA to arrive."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops

MAX_ROWS = 8  # the kernel's register tile holds at most 8 tokens
_GEOMETRY = dict(hidden=5120, experts=384, top_k=6, scale=1.5)


def route_reference(
    logits: torch.Tensor, bias: torch.Tensor, top_k: int, route_scale: float
) -> tuple:
    """(ids int32 [n, top_k], weights fp32 [n, top_k]) of fp64 router logits, as the checkpoint routes (noaux_tc, one
    group): the experts of the `top_k` largest `sqrt(softplus(logits)) + bias`, their unbiased scores normalized to
    sum 1 (`+ 1e-20`) and scaled by `route_scale`."""
    scores = torch.sqrt(F.softplus(logits.double()))
    ids = torch.topk(scores + bias.double(), top_k, dim=-1)[1]
    w = torch.gather(scores, 1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * route_scale
    return ids.to(torch.int32), w.float()


class Dsv4FusedRouter(OpWrapper):
    """`(ids int32 [n, 6], weights fp32 [n, 6])` of the MoE input `x` bf16 `[n, 5120]` (1 <= n <= 8): router logits
    `x @ weight^T` (bf16 `weight` `[384, 5120]`, fp32 accumulation), `scores = sqrt(softplus(logits))`, the six experts
    of the largest `scores + bias` (`bias` fp32 `[384]`, the checkpoint's `ffn.gate.bias`), their unbiased scores
    normalized to sum 1 (`+ 1e-20`) times `route_scale`. Ids are global expert ids. `counter` is an int32 `[1]` device
    word that is 0 between launches (the kernel's last CTA resets it); launches sharing it run in stream order."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="3 rows: the smallest step the target routes with this op (1..2 rows take the route variant)",
            spec=dict(n=3, **_GEOMETRY),
        ),
        Cell(why="8 rows: the largest decode step this router serves", spec=dict(n=8, **_GEOMETRY)),
    )
    note = (
        "Experts whose biased scores tie within the fp32 logits' rounding may be picked in another order or swapped "
        "for the next one; the test compares the rows without such a near-tie."
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
    ) -> tuple:
        ids, weights, _ = native_ops.dsv4_fused_router(x, weight, bias, counter, route_scale)
        return ids, weights

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
    ) -> tuple:
        """fp64 logits, then `route_reference`. `counter` does not change the result."""
        return route_reference(x.double() @ weight.double().t(), bias, 6, route_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
    ) -> None:
        # A counter left non-zero makes another CTA than the last one run the gate on partial logits.
        assert counter.dtype == torch.int32 and int(counter[0]) == 0, (
            "counter must be a zeroed int32 word"
        )


dsv4_fused_router = Dsv4FusedRouter()
