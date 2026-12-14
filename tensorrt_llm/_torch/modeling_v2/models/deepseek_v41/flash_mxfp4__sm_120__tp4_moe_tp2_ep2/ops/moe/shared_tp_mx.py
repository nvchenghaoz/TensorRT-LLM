# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert at 9..128 rows as a bf16 partial (``kernels/moe/shared_tp.py``): one
split-K launch of the gate and up GEMVs on the native block-scaled MMA with the SwiGLU
folded into its reduce (a separate reduce launch above 32 rows), then the down GEMV. The activations are quantized
per 1x32 block inside the GEMVs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.shared_tp import MAX_ROWS, shared_tp_partial

MIN_ROWS = 9
# DeepSeek-V4.1-Flash at tp4: hidden 5120, the shared expert's intermediate 2304 split four ways (576 per rank, held
# zero-padded to 640: the GEMVs run the 576 real columns as views), SwiGLU limit 10.
_GEOMETRY = dict(hidden=5120, part=576, part_p=640, limit=10.0)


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


def _dequant_rows_1x32(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return w.float().double() * torch.exp2(s.view(torch.uint8).double() - 127.0).repeat_interleave(
        32, dim=1
    )


class SharedTpMx(OpWrapper):
    """bf16 `[M, H]` partial `y = bf16(W2 qdq(bf16(silu(min(g, limit)) * clamp(u, -limit, limit))))`,
    `g = bf16(W1 qdq(x))`, `u = bf16(W3 qdq(x))`, of `x` bf16 `[M, H]` (9 <= M <= 128) on this rank's piece of the
    intermediate width: `w1` / `w3` E4M3 `[q, H]` (row views, unit column stride), `w2` E4M3 `[H, q]` (a column view:
    row stride >= q), `s1` / `s3` / `s2` their per-row 1x32 UE8M0 bytes (`[q, H/32]`, `[H, q/32]`). `qdq` is the 1x32
    UE8M0 / E4M3 quantization with the amax floored at 1e-4; `limit` the checkpoint's SwiGLU limit (0: unclamped).
    `counters` int32 (>= `kernels.moe.shared_tp.COUNTER_WORDS`) are the folded reduce's tile counters, zero between
    launches."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="9 rows: the smallest step on this path (16-row tile, SwiGLU folded)",
            spec=dict(m=9, **_GEOMETRY),
        ),
        Cell(why="32 rows: the largest folded step (32-row tile)", spec=dict(m=32, **_GEOMETRY)),
        Cell(
            why="100 rows: a 64-row tile with a partial last tile (separate SwiGLU reduce)",
            spec=dict(m=100, **_GEOMETRY),
        ),
        Cell(why="128 rows: the largest decode step on this path", spec=dict(m=128, **_GEOMETRY)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w3: torch.Tensor,
        s3: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        counters: torch.Tensor,
    ) -> torch.Tensor:
        return shared_tp_partial(x, w1, s1, w3, s3, w2, s2, limit, counters)

    def reference(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w3: torch.Tensor,
        s3: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        counters: torch.Tensor,
    ) -> torch.Tensor:
        """fp64 products of the exactly dequantized weights and the quantized activations, rounding where the kernels
        store (bf16 g, u, activation and output). `counters` does not change the result."""
        xq = qdq_fp8_1x32(x).double()
        g = (xq @ _dequant_rows_1x32(w1, s1).t()).float().bfloat16().float()
        u = (xq @ _dequant_rows_1x32(w3, s3).t()).float().bfloat16().float()
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        h = (F.silu(g) * u).bfloat16()
        return (qdq_fp8_1x32(h).double() @ _dequant_rows_1x32(w2, s2).t()).float().bfloat16()

    def is_valid(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w3: torch.Tensor,
        s3: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
        counters: torch.Tensor,
    ) -> None:
        # The kernels read x as dense rows, both row pieces with one row stride, whole 64-column K steps of the piece;
        # a counter left non-zero hands a tile's reduce to the wrong CTA.
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and 0 < x.shape[0] <= MAX_ROWS
        q = w1.shape[0]
        assert w3.shape == w1.shape and w1.stride() == w3.stride() and s1.stride() == s3.stride()
        assert w1.stride(1) == 1 and w2.stride(1) == 1 and q % 64 == 0 and w2.shape[1] == q
        assert s1.shape == (q, x.shape[1] // 32) and s2.shape == (w2.shape[0], q // 32)
        assert not bool(counters.any()), "the folded reduce's counters must be zero"


shared_tp_mx = SharedTpMx()
