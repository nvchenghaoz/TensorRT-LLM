# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's routed experts at 1..128 rows on FlashInfer's SM12x MXFP8 x MXFP4 decode chain, adapted for this
target (``kernels/moe/sm12x``): the Triton route (global ids remapped to this rank's window) with the MXFP8 q0 of the
rows, then ONE persistent CuTe DSL launch running fc1 + clamped SwiGLU + MXFP8 q1 and fc2 + the routing-weight
scatter, on the experts' storage as ``moe_weights.load_routed_experts`` prepares it for the CUTLASS MoE (read in
place)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .cutlass_w4a8_mxfp4_moe import dequant_mxfp4_prepared

MAX_ROWS = 128
# DeepSeek-V4.1-Flash at tp4 with moe tp2 x ep2: 192 of the 384 experts per rank, the intermediate 2304 split in two.
_GEOMETRY = dict(hidden=5120, inter=1152, experts=384, local=192, top_k=6, limit=10.0)


def mxfp8_round_trip(t: torch.Tensor) -> torch.Tensor:
    """MXFP8 quantize-dequantize along the last dim (UE8M0 scale per 32: amax / 448 rounded up to a power of two,
    amax floored at 1e-4), in fp32."""
    g = t.float().unflatten(-1, (-1, 32))
    bits = (g.abs().amax(-1).clamp_min(1e-4) / 448.0).view(torch.int32)
    exp = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()).clamp(1, 254)
    scale = (exp << 23).view(torch.float32).unsqueeze(-1)
    return ((g / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def routed_reference(
    x, topk_ids, topk_weights, w31, w31_sf, w2, w2_sf, swiglu_limit, slot_start
) -> torch.Tensor:
    """bf16 `[n, H]`: sum over the picks of this rank's window `[slot_start, slot_start + E)` of
    `w * W2_e mxfp8(act(W31_e mxfp8(x)))`, `act(up | gate) = silu(min(gate, limit)) * clamp(up, -limit, limit)`, the
    weights dequantized exactly, fp64 products, fp32 values between them."""
    local, inter = w31.shape[0], w31.shape[1] // 2
    xq = mxfp8_round_trip(x).double()
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    rel = topk_ids.long() - slot_start
    for e in rel[(rel >= 0) & (rel < local)].unique().tolist():
        tok, slot = (rel == e).nonzero(as_tuple=True)
        h = (xq[tok] @ dequant_mxfp4_prepared(w31[e], w31_sf[e]).double().t()).float()
        up, gate = h[:, :inter], h[:, inter:]
        act = torch.nn.functional.silu(gate.clamp(max=swiglu_limit)) * up.clamp(
            -swiglu_limit, swiglu_limit
        )
        y = mxfp8_round_trip(act).double() @ dequant_mxfp4_prepared(w2[e], w2_sf[e]).double().t()
        out.index_add_(0, tok, y * topk_weights[tok, slot].double().unsqueeze(1))
    return out.to(torch.bfloat16)


class Sm12xW4a8Moe(OpWrapper):
    """This rank's partial sum of the routed experts, bf16 `[n, H]` (1 <= n <= 128):
    `sum_k w[t, k] * W2_e(mxfp8(act(W31_e mxfp8(x_t))))` over the picks `e = topk_ids[t, k]` inside this rank's window
    `[slot_start, slot_start + E)` (other picks contribute nothing), `act(up | gate) = silu(min(gate, limit)) *
    clamp(up, -limit, limit)`, `mxfp8` one UE8M0 scale per 32 rounded up.

    Operands: `x` bf16 `[n, H]`; `topk_ids` int32 `[n, k]` global expert ids, `topk_weights` fp32 `[n, k]`
    (`dsv4_fused_router`); `w31` int64 `[E, 2I, H/16]` (per local expert the packed E2M1 rows of w3 (up) then w1
    (gate)), `w31_sf` int32 `[E, 2I, H/128]` their UE8M0 scales 128x4-swizzled per expert, `w2` int64 `[E, H, I/16]`,
    `w2_sf` int32 `[E, H, I/128]` (`moe_weights.load_routed_experts`); `swiglu_limit` the checkpoint's limit.
    Load-time state (`kernels/moe/sm12x/chain.make_workspaces`, shared by the layers): `route_ws` the route workspace
    of this row count, `sync` / `split_scratch` / `split_counters` the fused kernel's control words and split-K
    scratch, zero between launches.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="3 rows on EP rank 0: the smallest step that routes in its own launch (1..2 fold it into the router)",
            spec=dict(n=3, slot_start=0, **_GEOMETRY),
        ),
        Cell(
            why="8 rows on EP rank 1 (the upper expert window): the largest step behind the fused router",
            spec=dict(n=8, slot_start=192, **_GEOMETRY),
        ),
        Cell(
            why="43 rows on EP rank 0: the smallest step past the decode route's 256 pairs (FlashInfer's route)",
            spec=dict(n=43, slot_start=0, **_GEOMETRY),
        ),
        Cell(
            why="128 rows on EP rank 1: the largest decode step on this chain",
            spec=dict(n=128, slot_start=192, **_GEOMETRY),
        ),
    )
    note = (
        "fc2 scatter-adds each pick's bf16 row into the output with atomics, so the summation order of a row's picks "
        "varies between launches. The reference keeps the fc1 output and the activation in fp32 where the kernel "
        "stages them in its own precision."
    )

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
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
    ) -> torch.Tensor:
        from ...kernels.moe.sm12x.chain import out_buffers, run_fc12
        from ...kernels.moe.sm12x.mxfp8_q0_route import mxfp8_q0_route_triton

        m, hidden = x.shape
        local, inter = w31.shape[0], w31.shape[1] // 2
        buf, q1, sf1, out = out_buffers(m, topk_ids.shape[1], local, inter, hidden, x.device)
        route = mxfp8_q0_route_triton(
            x, topk_ids, topk_weights, local, workspace=route_ws, expert_offset=slot_start, zero_buf=buf,
            enable_pdl=True,
        )  # fmt: skip
        return run_fc12(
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

    def reference(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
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
    ) -> torch.Tensor:
        """`routed_reference`; the workspaces do not change the result."""
        return routed_reference(
            x, topk_ids, topk_weights, w31, w31_sf, w2, w2_sf, swiglu_limit, slot_start
        )

    def is_valid(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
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
        # The route kernel reads the pairs and writes the rows of the workspace it is handed: one made for another row
        # count routes a prefix of the pairs or leaves stale rows in place.
        assert route_ws.dst_rows.numel() == topk_ids.numel(), (
            "route_ws must be the workspace of this row count"
        )
        assert topk_ids.dtype == torch.int32, "ids are read as int32"
        # Non-zero control words or split counters hand a tile to the wrong CTA.
        assert not bool(sync.any()) and not bool(split_counters.any()), (
            "the kernel's control words must be zero"
        )


sm12x_w4a8_moe = Sm12xW4a8Moe()
