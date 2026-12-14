# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert at 1..8 rows (``kernels/moe/shared_decode.py``): three small PDL-chained
Triton launches (x quantization; gate | up; SwiGLU + requantization + down) on the same weights and the same
1x128 activation quantization as ``shared_expert_fp8_1x128``, sized to co-reside with the routed experts."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.shared_decode import MAX_TOKENS, shared_decode_mlp

K_BLOCK = 128
# DeepSeek-V4.1-Flash at tp4: hidden 5120, the shared expert's intermediate 2304 split four ways (576 per rank),
# padded to the K block (640), SwiGLU limit 10.
_GEOMETRY = dict(hidden=5120, part=576, part_p=640, limit=10.0)


def qdq_rows_1x128(x: torch.Tensor) -> torch.Tensor:
    """Per row and 128 columns: E4M3 with the power-of-two scale `2^ceil(log2(max(amax, 1e-10) / 448))`, dequantized
    (per_token_quant_and_transform's quantization), in fp32."""
    v = x.float().unflatten(-1, (-1, K_BLOCK))
    s = torch.exp2(torch.ceil(torch.log2(v.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)))
    return ((v / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).flatten(-2)


class SharedDecodeFp81x128(OpWrapper):
    """`y = W2 qdq(bf16(silu(min(g, limit)) * clamp(u, -limit, limit)))`, `(g | u) = bf16(W13 qdq(x))`, bf16 `[n, H]`
    in and out (1 <= n <= 8), on this rank's piece of the intermediate width: `w13` E4M3 `[2P, H]` the piece's w1
    (gate) rows then its w3 (up) rows, `w2` E4M3 `[H, P]` the same piece as columns, `P` a multiple of 128 (zero rows
    and columns past the real piece add exactly zero); `s13` fp32 `[2P, H/128]` / `s2` fp32 `[H, P/128]` their
    per-row power-of-two scales (``moe_weights.load_shared_expert``). `qdq` is the 1x128 E4M3 quantization with a
    rounded-up power-of-two scale; `limit` the checkpoint's SwiGLU limit (0: unclamped)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="one row: a one-request decode step", spec=dict(n=1, **_GEOMETRY)),
        Cell(why="8 rows: the largest decode step on this path", spec=dict(n=8, **_GEOMETRY)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> torch.Tensor:
        return shared_decode_mlp(x, w13, s13, w2, s2, limit)

    def reference(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> torch.Tensor:
        """fp64 products of the exactly dequantized weights and the quantized activations, rounding where the kernel
        stores (bf16 gate | up, bf16 activation)."""
        p = w2.shape[1]
        w13f = w13.float().double() * s13.double().repeat_interleave(K_BLOCK, dim=1)
        w2f = w2.float().double() * s2.double().repeat_interleave(K_BLOCK, dim=1)
        gu = (qdq_rows_1x128(x).double() @ w13f.t()).float().bfloat16().float()
        gate, up = gu[:, :p], gu[:, p:]
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        h = (F.silu(gate) * up).bfloat16()
        return (qdq_rows_1x128(h).double() @ w2f.t()).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> None:
        # The token tile holds MAX_TOKENS rows; the kernels read whole 128-column blocks of the piece and dense rows.
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and 0 < x.shape[0] <= MAX_TOKENS
        assert x.stride(1) == 1 and w13.is_contiguous() and w2.is_contiguous()
        p = w2.shape[1]
        assert p % K_BLOCK == 0 and w13.shape == (2 * p, x.shape[1]) and w2.shape[0] == x.shape[1]
        assert s13.dtype == s2.dtype == torch.float32, "per-row fp32 power-of-two scales"


shared_decode_fp8_1x128 = SharedDecodeFp81x128()
