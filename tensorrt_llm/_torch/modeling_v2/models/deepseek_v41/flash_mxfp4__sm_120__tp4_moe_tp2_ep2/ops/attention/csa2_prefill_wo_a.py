# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The grouped O-A of a prefill-sized step (above 128 rows): one Triton launch for the attention output's inverse RoPE,
MXFP8 quantization and split into groups (``kernels/attention/wo_a_prefill.py``), then FlashInfer's MXFP8 GEMM per
group (`trtllm::flashinfer_mm_mxfp8`, as `mxfp8_linear`) on the checkpoint's block-32 O-A.

The chain it replaces ran `csa2_rope_inplace` (inverse, in place) and, per group, a strided copy and
`trtllm::mxfp8_quantize` ahead of the same GEMM: per row 16 KB read and written by the rotation, 8 KB per group by the
copy and 8 KB per group read by the quantization, against one 16 KB read and one 8 KB code write here (the old SM120
stack's `prefill_wo_quant`, there before a 128x128-block FP8 BMM).

Why not that BMM: its 128x128 block scales are not this checkpoint's O-A format. The native release stores O-A as E4M3
with 32x32 UE8M0 blocks; restating it per 128x128 would requantize the weight (values whose 32x32 block had a smaller
scale lose low bits or flush) and keep a second copy (2 x 1024 x 4096 bytes a layer, 320 MiB over 40 layers a rank),
while the two per-group GEMMs of 1024 x 4096 at prefill rows already fill the GPU (the BMM's only gain would be one
launch). The prefill time is in the activation's memory passes, which this op removes.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_rope_inplace,
)

from ...kernels.attention.wo_a_prefill import inv_rope_mxfp8_grouped
from ..gemm.mxfp8_linear import mxfp8_linear


class Csa2PrefillWoA(OpWrapper):
    """`out[:, g*R:(g+1)*R] = mxfp8(rope^-1(o)[:, g*W:(g+1)*W]) @ W_g.T`, bf16 `[M, G*R]`, M above 128.

    `o` bf16 `[M, heads * head_dim]` (the attention output, heads of `head_dim = 512` whose last `rope_dim` channels
    carry interleaved RoPE; contiguous; not modified), `pos` int32 `[M]`, `cos_sin` the engine's `[P, rope_dim]`
    float32 table (`csa2_stock_rope_table`); `weight` the checkpoint's grouped E4M3 O-A `[G, R, W]` (contiguous,
    `W = heads * head_dim / G`) with its swizzled per-row 1x32 UE8M0 scales `weight_scale` `[G, S]`
    (`mxfp8_weight_scales` of `[G, R, W / 32]`). `mxfp8(.)` is `trtllm::mxfp8_quantize`'s quantization.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4, 129 rows (the smallest step above the decode projections): the rank's 16 heads into its 2 of 8 "
            "O-A groups (1024 x 4096 each), a partial 128-row scale tile",
            spec=dict(m=129),
        ),
        Cell(
            why="tp4 prefill, 2049 rows: a 2048-token prompt chunk and one decode row",
            spec=dict(m=2049),
        ),
        Cell(why="tp4 prefill, a full 8192-row chunk", spec=dict(m=8192)),
    )
    note = """
    The kernel rotates with mla_rope_inplace's instruction sequence and quantizes byte-equal to
    `trtllm::mxfp8_quantize` (the chain it replaces, so the step's output is unchanged); the reference rotates in the
    checkpoint's complex form (`csa2_rope_inplace.reference`) and quantizes with `mxfp8_quantize.reference`
    (`mxfp8_linear.reference`), so a rotated element may sit one bf16 step apart and move one E4M3 code of a
    4096-long dot product, plus the FP32 accumulation order and one bf16 rounding.
    """

    def __call__(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        head_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        groups = weight.shape[0]
        codes, scales = inv_rope_mxfp8_grouped(o, pos, cos_sin, groups, rope_dim)
        out = [
            torch.ops.trtllm.flashinfer_mm_mxfp8(
                codes[g], scales[g], weight[g], weight_scale[g], torch.bfloat16
            )
            for g in range(groups)
        ]
        return torch.cat(out, dim=1)

    def reference(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        head_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        """The inverse rotation (`csa2_rope_inplace.reference`, bf16), then the grouped `mxfp8_linear.reference`
        (each group's slice quantized by `mxfp8_quantize.reference`, FP32 products, one bf16 rounding)."""
        m = o.shape[0]
        rot = csa2_rope_inplace.reference(o.reshape(m, -1, head_dim), pos, cos_sin, True)
        return mxfp8_linear.reference(rot.reshape(m, -1), weight, weight_scale)

    def is_valid(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        head_dim: int,
        rope_dim: int,
    ) -> None:
        assert o.dtype == torch.bfloat16 and o.dim() == 2 and o.is_contiguous(), (
            "o is the contiguous bf16 [M, heads * 512] attention output (rows read at a compile-time stride)"
        )
        assert head_dim == 512 and rope_dim % 2 == 0 and rope_dim <= 64, (
            "heads of 512 channels: the kernel's tile is one head of 16 blocks of 32"
        )
        assert (
            weight.dtype == torch.float8_e4m3fn and weight.dim() == 3 and weight.is_contiguous()
        ), "weight is the grouped E4M3 O-A [G, R, W]: the GEMM reads each group as dense rows"
        groups, _, width = weight.shape
        assert o.shape[1] == groups * width and width % head_dim == 0, "whole heads per group"
        assert (
            weight_scale.dtype == torch.uint8
            and weight_scale.dim() == 2
            and weight_scale.shape[0] == groups
        ), "weight_scale is the per-group swizzled bytes [G, S] (mxfp8_weight_scales)"
        assert pos.dtype == torch.int32 and pos.shape == (o.shape[0],), "pos is int32 [M]"
        assert (
            cos_sin.dtype == torch.float32 and cos_sin.dim() == 2 and cos_sin.shape[1] == rope_dim
        ), "cos_sin is the engine's [P, rope_dim] layout (all cos, then all sin)"


csa2_prefill_wo_a = Csa2PrefillWoA()
