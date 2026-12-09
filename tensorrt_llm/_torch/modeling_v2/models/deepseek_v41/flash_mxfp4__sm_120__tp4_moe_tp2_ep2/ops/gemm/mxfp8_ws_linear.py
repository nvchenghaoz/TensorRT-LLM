# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The replicated Engram WKV projection of a prefill-sized step: the activation quantized to MXFP8
(`trtllm::mxfp8_quantize`), then, at the row counts where it was measured faster, the persistent warp-specialized
MXFP8 GEMM of this ModelCore (`csrc/czieMxfp8Ws*`, `czie_mxfp8_ws_mm`, from cz-inference-engine through the
DeepSeek-V4.1-Flash-1017 SM120 ModelCore's `ops/linear/mxfp8_ws.py`), else FlashInfer's MXFP8 GEMM
(`trtllm::flashinfer_mm_mxfp8`, as `mxfp8_linear`).

The warp-specialized GEMM: BM 128 x BN 128 x BK 128, a 3-stage TMA ring, one persistent CTA per SM, m16 sub-tiles past
M skipped; it reads the weight's raw 32x32 UE8M0 block scales `[N/32, K/32]` (`raw_block_scales`, 150 KiB a layer for
the WKV). Per output one FP32 chain over K in ascending order of 32-wide block-scaled MMAs, then one BF16 rounding:
the chain of FlashInfer mm_mxfp8's CUTLASS arm (the engine measured it torch.equal at these rows).

Where it serves (cz-inference-engine, a TP4 rank's real WKV [25600, 6144], L2 cold, FlashInfer CUTLASS -> this
kernel): M 2048 897 -> 893 us (flat: not served), M 2079 963 -> 935 us. The gain is the partial last 128-row tile
(the skipped m16 sub-tiles) and persistence, so it serves the step sizes just above a 2048-row prompt chunk:
`WS_ROWS` (a 2048-token chunk with up to 64 decode rows beside it). Nothing was measured outside 2048..2112 rows.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops
from .mxfp8_linear import mxfp8_linear

WS_ROWS = (2049, 2112)  # rows the warp-specialized GEMM serves (both ends measured)
WS_SHAPES = frozenset({(25600, 6144)})  # (N, K) it serves: the Engram WKV
_WS_CONFIG = (
    128,
    128,
    3,
    0,
)  # (BN, BK, stages, TMA-store epilogue): the engine's served instantiation


class Mxfp8WsLinear(OpWrapper):
    """`y = mxfp8(x) @ W.T`, bf16 `[M, N]` (the replicated Engram WKV of a step above the shard's rows).

    `x` bf16 `[M, K]` with unit column stride; `weight` the checkpoint's E4M3 `[N, K]` (contiguous) with its swizzled
    per-row 1x32 UE8M0 scales `weight_scale` (`mxfp8_weight_scales`, FlashInfer's operand) and its raw 32x32 block
    bytes `weight_scale32` uint8 `[N/32, K/32]` (`raw_block_scales`, the warp-specialized GEMM's operand). `mxfp8(x)`
    is `trtllm::mxfp8_quantize`'s quantization.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="Engram WKV [25600, 6144], 2049 rows (a 2048-token prompt chunk and one decode row): the "
            "warp-specialized GEMM's first row count",
            spec=dict(m=2049, n=25600, k=6144),
        ),
        Cell(
            why="Engram WKV, 2112 rows (a 2048-token chunk and 64 decode rows): the warp-specialized GEMM's last",
            spec=dict(m=2112, n=25600, k=6144),
        ),
        Cell(
            why="Engram WKV, 2048 rows (a full chunk): FlashInfer's GEMM, just below the served rows",
            spec=dict(m=2048, n=25600, k=6144),
        ),
        Cell(
            why="Engram WKV, 300 rows (a short prompt): FlashInfer's GEMM",
            spec=dict(m=300, n=25600, k=6144),
        ),
    )
    note = """
    The activation is quantized by `trtllm::mxfp8_quantize` and `reference` quantizes with its rule
    (`mxfp8_linear.reference`), so op and reference differ in the FP32 accumulation order and the one bf16 rounding.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale32: torch.Tensor,
    ) -> torch.Tensor:
        data, scales = torch.ops.trtllm.mxfp8_quantize(
            x if x.is_contiguous() else x.contiguous(), True
        )
        m = x.shape[0]
        if WS_ROWS[0] <= m <= WS_ROWS[1] and tuple(weight.shape) in WS_SHAPES:
            out = torch.empty((m, weight.shape[0]), dtype=torch.bfloat16, device=x.device)
            native_ops.czie_mxfp8_ws_mm(
                [data], [scales], [weight], [weight_scale32], [out], *_WS_CONFIG, 0
            )
            return out
        return torch.ops.trtllm.flashinfer_mm_mxfp8(
            data, scales, weight, weight_scale, torch.bfloat16
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale32: torch.Tensor,
    ) -> torch.Tensor:
        """`mxfp8_linear.reference`: the activation quantized by `mxfp8_quantize.reference` and dequantized, times
        the dequantized weight, in FP32, rounded once to bf16."""
        return mxfp8_linear.reference(x, weight, weight_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale32: torch.Tensor,
    ) -> None:
        mxfp8_linear.is_valid(x, weight, weight_scale)
        assert weight.dim() == 2, "one weight (no groups)"
        n, k = weight.shape
        # The warp-specialized GEMM reads one byte per 32 x 32 block: per-row scales would be read as blocks.
        assert weight_scale32.dtype == torch.uint8 and weight_scale32.shape == (n // 32, k // 32), (
            "weight_scale32 is the raw 32x32 block bytes [N/32, K/32] (raw_block_scales)"
        )
        assert weight_scale32.stride(1) == 1 and weight_scale32.stride(0) % 4 == 0, (
            "the block bytes' rows are read as u32 words"
        )


mxfp8_ws_linear = Mxfp8WsLinear()
