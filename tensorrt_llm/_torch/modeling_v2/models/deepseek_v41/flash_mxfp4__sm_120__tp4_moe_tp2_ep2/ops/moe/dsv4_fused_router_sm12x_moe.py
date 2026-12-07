# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router and this rank's routed experts at 1..2 rows in two launches: the fused router whose last CTA also
writes the SM12x chain's route and the rows' MXFP8 q0 (``csrc/dsv4FusedRouter.cu``, the route variant: what
``sm12x_w4a8_moe``'s Triton route writes, for this rank's window, and the zero fill of the chain's buffer), then the
persistent fc1 + fc2 launch of ``sm12x_w4a8_moe``. Two kernels that run as one unit, so one op."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops
from .dsv4_fused_router import route_reference
from .sm12x_w4a8_moe import routed_reference

MAX_ROWS = 2  # the route variant's served sizes (one or two requests per decode step)
_GEOMETRY = dict(hidden=5120, inter=1152, experts=384, local=192, top_k=6, limit=10.0, scale=1.5)


class Dsv4FusedRouterSm12xMoe(OpWrapper):
    """`(ids int32 [n, 6], weights fp32 [n, 6], routed bf16 [n, H])` of the MoE input `x` bf16 `[n, 5120]`
    (1 <= n <= 2): `(ids, weights)` as `dsv4_fused_router` computes them from `gate_weight` / `gate_bias`, and
    `routed` as `sm12x_w4a8_moe` computes this rank's partial sum from them. Operands as those two ops take them;
    `counter` is the router's arrival word, `route_ws` the chain's route workspace of this row count."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="one row on EP rank 0: a one-request decode step",
            spec=dict(n=1, slot_start=0, **_GEOMETRY),
        ),
        Cell(
            why="two rows on EP rank 1 (the upper expert window): the largest step the route variant serves",
            spec=dict(n=2, slot_start=192, **_GEOMETRY),
        ),
    )
    note = (
        "As dsv4_fused_router and sm12x_w4a8_moe: near-tied picks may differ from the fp64 routing, and fc2 "
        "scatter-adds a row's picks with atomics."
    )

    def __call__(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
        route_ws,
        sync: torch.Tensor,
        split_scratch: torch.Tensor,
        split_counters: torch.Tensor,
    ) -> tuple:
        from ...kernels.moe.sm12x.chain import out_buffers, run_fc12

        m, hidden = x.shape
        local, inter = w31.shape[0], w31.shape[1] // 2
        buf, q1, sf1, out = out_buffers(m, 6, local, inter, hidden, x.device)
        ws = route_ws
        ids, weights, _ = native_ops.dsv4_fused_router_route(
            x, gate_weight, gate_bias, counter, route_scale, slot_start, local, ws.offsets, ws.token_map,
            ws.token_weights, ws.dst_rows, ws.scale_dst_rows, ws.q_out, ws.scale_out, buf,
        )  # fmt: skip
        route = (ws.offsets, ws.token_map, ws.token_weights, ws.q_out, ws.scale_out)
        run_fc12(
            route,
            w31,
            w31_sf,
            w2,
            w2_sf,
            m,
            q1,
            sf1,
            out,
            swiglu_limit,
            sync,
            split_scratch,
            split_counters,
        )
        return ids, weights, out

    def reference(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
        route_ws,
        sync: torch.Tensor,
        split_scratch: torch.Tensor,
        split_counters: torch.Tensor,
    ) -> tuple:
        """fp64 router logits -> `route_reference` -> `routed_reference`. The counter and workspaces do not change
        the result."""
        ids, weights = route_reference(
            x.double() @ gate_weight.double().t(), gate_bias, 6, route_scale
        )
        routed = routed_reference(x, ids, weights, w31, w31_sf, w2, w2_sf, swiglu_limit, slot_start)
        return ids, weights, routed

    def is_valid(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        counter: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
        route_ws,
        sync: torch.Tensor,
        split_scratch: torch.Tensor,
        split_counters: torch.Tensor,
    ) -> None:
        # The router writes the route into the workspace it is handed: one made for another row count leaves the
        # rows of the missing pairs stale. Non-zero arrival or control words hand work to the wrong CTA.
        assert route_ws.dst_rows.numel() == 6 * x.shape[0], (
            "route_ws must be the workspace of this row count"
        )
        assert int(counter[0]) == 0, "the router's arrival word must be zero"
        assert not bool(sync.any()) and not bool(split_counters.any()), (
            "the kernel's control words must be zero"
        )


dsv4_fused_router_sm12x_moe = Dsv4FusedRouterSm12xMoe()
