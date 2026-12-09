# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router and this rank's routed experts at 9..128 rows in three PDL-chained Triton launches, ported from
cz-inference-engine (``kernels/moe/czie_router.py``, ``czie_persist.py``): the router's split-K GEMM, its epilogue
(top-6 routing, the rows' 1x32 MXFP8 quantization and the routing pack of this rank's window) and ONE persistent w13
+ SwiGLU + w2 launch that leaves one FP32 row per local pick. ``moe_pair_reduce`` sums them per token."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.czie_persist import MAX_WEIGHT_SCALE_BYTE, persist_rows
from ...kernels.moe.czie_router import gate_route
from .cutlass_w4a8_mxfp4_moe import dequant_mxfp4_prepared
from .dsv4_fused_router import route_reference

MIN_ROWS, MAX_ROWS = 9, 128
_GEOMETRY = dict(hidden=5120, inter=1152, experts=384, local=192, top_k=6, limit=10.0, scale=1.5)


def _pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    return (e << 23).view(torch.float32)


def qdq_fp8_1x32(x: torch.Tensor) -> torch.Tensor:
    """1x32 UE8M0 / E4M3 quantize-dequantize (amax floored at 1e-4, scale = 2^ceil(log2(amax * fp32(1/448))),
    clamp +-448), the kernels' activation quantization, in fp32."""
    xf = x.float().unflatten(-1, (-1, 32))
    s = _pow2_ceil(xf.abs().amax(-1, keepdim=True).clamp_min(1e-4) * torch.tensor(1.0 / 448.0))
    return ((xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).flatten(-2)


def sorted_pairs(ids: torch.Tensor, slot_start: int, local: int) -> tuple:
    """(pos int32 [T * k], order): the stable sort of the flat picks by local expert; `pos[f]` is pick f's sorted
    position, -1 for a pick outside `[slot_start, slot_start + local)`; `order` the local picks in sorted order."""
    flat = ids.reshape(-1).long() - slot_start
    key = torch.where((flat >= 0) & (flat < local), flat, torch.full_like(flat, local))
    order = torch.sort(key, stable=True).indices
    n = int((key < local).sum())
    pos = torch.full_like(flat, -1)
    pos[order[:n]] = torch.arange(n, device=ids.device)
    return pos.to(torch.int32), order[:n]


class CzieMoeDecode(OpWrapper):
    """`(weights fp32 [T, 6], ids int64 [T, 6], pos int32 [T * 6], rows fp32 [T * 6, H])` of the MoE input `x` bf16
    `[T, 5120]` (9 <= T <= 128): the router as `dsv4_fused_router` defines it (`gate_weight` bf16 `[384, 5120]`,
    `gate_bias` fp32 `[384]`, top-6, `route_scale`), and per local pick (pick `f` of the flat `[T * 6]` picks inside
    this rank's window `[slot_start, slot_start + E)`) its expert's FP32 output row at sorted position `pos[f]`
    (`-1`: not local; the local picks stably sorted by expert; rows past the local picks are unspecified):
    `row = W2_e qdq(bf16(w * act(bf16(W1_e qdq(x_t)), bf16(W3_e qdq(x_t)))))`, `act(g, u) = silu(min(g, limit)) *
    clamp(u, -limit, limit)`, `qdq` the 1x32 UE8M0 / E4M3 quantization, `w` the pick's routing weight.

    Expert operands as `moe_weights.load_routed_experts` prepares them: `w13` uint8 `[E, 2I, H/2]` (the packed E2M1
    rows of w3 (up) then w1 (gate), a view of the stored `w31`), `s13` uint8 `[E, 2I * H/32]` their 128x4-swizzled
    UE8M0 bytes, `w2` uint8 `[E, H, I/2]`, `s2` uint8 `[E, H * I/32]`; `descs` the TMA descriptors of `w13` / `w2`
    (`czie_persist.weight_descriptors`, built at load). `router_counter` (int32 `[2]`) and `persist_ctl` are zeroed
    load-time words the kernels reset themselves.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="9 rows on EP rank 0: the smallest step on this path (w13 split-K 3)",
            spec=dict(t=9, slot_start=0, **_GEOMETRY),
        ),
        Cell(
            why="48 rows on EP rank 1 (the upper expert window): w13 split-K 2",
            spec=dict(t=48, slot_start=192, **_GEOMETRY),
        ),
        Cell(
            why="128 rows: the largest decode step on this path (no w13 split-K, the 128-row router tile)",
            spec=dict(t=128, slot_start=0, **_GEOMETRY),
        ),
    )
    note = (
        "Experts whose biased scores tie within the fp32 logits' rounding may be picked differently from the fp64 "
        "routing; the test compares the picks and rows of the tokens without such a near-tie."
    )

    def __call__(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        descs: tuple,
        swiglu_limit: float,
        slot_start: int,
        router_counter: torch.Tensor,
        persist_ctl: torch.Tensor,
    ) -> tuple:
        t = x.shape[0]
        weights, ids, rd = gate_route(
            x, gate_weight, gate_bias, 6, route_scale, slot_start, w13.shape[0], router_counter
        )
        rows = persist_rows(rd, w13, s13, w2, s2, descs, swiglu_limit, persist_ctl, t, 6)
        return weights, ids, rd.pos, rows

    def reference(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        descs: tuple,
        swiglu_limit: float,
        slot_start: int,
        router_counter: torch.Tensor,
        persist_ctl: torch.Tensor,
    ) -> tuple:
        """fp64 router logits -> `route_reference`; then, per local pick in sorted order, fp64 products of the exactly
        dequantized operands, rounding where the kernels store (bf16 g, u and activation; the 1x32 quantizations).
        The descriptors, counter and control words do not change the result."""
        ids, weights = route_reference(
            x.double() @ gate_weight.double().t(), gate_bias, 6, route_scale
        )
        local, rows2i, kh = w13.shape
        inter, hidden = rows2i // 2, kh * 2
        pos, order = sorted_pairs(ids, slot_start, local)
        xq = qdq_fp8_1x32(x).double()
        out = torch.zeros(ids.numel(), hidden, dtype=torch.float32, device=x.device)
        tok = order // 6
        expert = ids.reshape(-1).long()[order] - slot_start
        wsel = weights.reshape(-1)[order]
        w13i = w13.view(torch.int64).view(local, rows2i, kh // 8)
        s13i = s13.view(torch.int32).view(local, rows2i, hidden // 128)
        w2i = w2.view(torch.int64).view(local, hidden, inter // 16)
        s2i = s2.view(torch.int32).view(local, hidden, inter // 128)
        for e in expert.unique().tolist():
            sel = (expert == e).nonzero(as_tuple=True)[0]
            fc1 = dequant_mxfp4_prepared(w13i[e], s13i[e]).double()
            up = (xq[tok[sel]] @ fc1[:inter].t()).float().bfloat16().float()
            gate = (xq[tok[sel]] @ fc1[inter:].t()).float().bfloat16().float()
            act = torch.nn.functional.silu(gate.clamp(max=swiglu_limit)) * up.clamp(
                -swiglu_limit, swiglu_limit
            )
            h = (wsel[sel].float().unsqueeze(1) * act).bfloat16()
            y = qdq_fp8_1x32(h).double() @ dequant_mxfp4_prepared(w2i[e], s2i[e]).double().t()
            out[sel] = y.float()
        return weights, ids.long(), pos, out

    def is_valid(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        descs: tuple,
        swiglu_limit: float,
        slot_start: int,
        router_counter: torch.Tensor,
        persist_ctl: torch.Tensor,
    ) -> None:
        # The kernel widens E2M1 to E4M3 by adding 6 to each scale byte: a byte above MAX_WEIGHT_SCALE_BYTE wraps.
        assert int(s13.max()) <= MAX_WEIGHT_SCALE_BYTE and int(s2.max()) <= MAX_WEIGHT_SCALE_BYTE
        # Non-zero arrival or control words hand the routing / a tile to the wrong CTA.
        assert not bool(router_counter.any()) and not bool(persist_ctl.any()), (
            "control words must be zero"
        )
        # The kernels read x and the router weight as dense rows.
        assert x.is_contiguous() and gate_weight.is_contiguous()


czie_moe_decode = CzieMoeDecode()
