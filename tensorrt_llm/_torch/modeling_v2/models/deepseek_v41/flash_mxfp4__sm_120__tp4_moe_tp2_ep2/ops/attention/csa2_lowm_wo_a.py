# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The grouped O-A of a decode step of 1..8 rows in one launch (``csrc/csa2LowMWo.cu``): the attention output's
inverse RoPE, its MXFP8 quantization and the grouped E4M3 GEMM.

The kernel stages its weight rows and their 1x32 scales before ``griddepcontrol.wait`` and triggers its dependents
at its start, so the O-B launch behind it (``csa2_lowm_gemm``) stages its own weights meanwhile, and the mixed decode's
split merge ahead of it may trigger it first. The weight is read as the checkpoint stores it (E4M3 with per-row 1x32
UE8M0 scales), and the activation is quantized to MXFP8 as for every other projection here.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_rope_inplace,
)

from ... import native_ops
from ..gemm.csa2_lowm_gemm import assert_scale_range

MAX_ROWS = 8
# (warps, cluster_k, row_tiles) per decode row count, from a 40-layer cold-L2 PDL graph chain sweep at the TP4 rank
# shapes (O-A [2 groups, 1024, 4096], O-B [5120, 2048]).
_CONFIGS = {m: ((4, 2, 2) if m <= 2 else (8, 4, 2)) for m in range(1, MAX_ROWS + 1)}


class Csa2LowMWoA(OpWrapper):
    """`out[:, g*R:(g+1)*R] = mxfp8(rope^-1(o)[:, g*W:(g+1)*W]) @ W_g.T`, bf16 `[M, G*R]`, M 1..8.

    `o` bf16 `[M, heads * head_dim]` (the attention output, heads of `head_dim` whose last `rope_dim` channels carry
    interleaved RoPE; unit column stride, 16-byte aligned rows; not modified), `pos` int32 `[M]` (`0 <= pos < P`: the
    step's positions, which the forward RoPE of the same rows reads too), `cos_sin` the engine's `[P, rope_dim]`
    float32 table (`csa2_stock_rope_table`); `weight` the checkpoint's E4M3 `[G*R, W]`
    (contiguous, `W = heads * head_dim / G`) with its per-row 1x32 UE8M0 scales `weight_scale` uint8 `[G*R, W/32]`
    (row-major, as the loader expands the 32x32 blocks).
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {m} row(s): the rank's 16 heads into its 2 of 8 O-A groups (1024 x 4096 each)",
            spec=dict(m=m),
        )
        for m in (1, 2, 5, 8)
    )
    note = """
    The kernel rotates with mla_rope_inplace's instruction sequence and quantizes byte-equal to
    `trtllm::mxfp8_quantize`; the reference rotates in the checkpoint's complex form (`csa2_rope_inplace.reference`)
    and quantizes with `mxfp8_quantize.reference`, so a rotated element may sit one bf16 step apart, and the products
    then differ by what such a step moves in one E4M3 code, plus the FP32 accumulation order.
    """

    def __call__(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        groups: int,
        head_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        return native_ops.csa2_lowm_wo_a(
            o,
            pos,
            cos_sin,
            weight,
            weight_scale,
            groups,
            head_dim,
            head_dim - rope_dim,
            *_CONFIGS[o.shape[0]],
        )

    def reference(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        groups: int,
        head_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        """The inverse rotation (`csa2_rope_inplace.reference`, bf16), each group's slice quantized by
        `mxfp8_quantize.reference` and dequantized, times the dequantized weight in FP32, rounded once to bf16."""
        m = o.shape[0]
        rot = csa2_rope_inplace.reference(o.reshape(m, -1, head_dim), pos, cos_sin, True)
        rot = rot.reshape(m, groups, -1)
        width = rot.shape[-1]
        rows = weight.shape[0] // groups
        w = weight.float() * torch.exp2(weight_scale.float() - 127).repeat_interleave(32, 1)
        w = w.view(groups, rows, width)
        out = []
        for g in range(groups):
            data, sb = mxfp8_quantize.reference(rot[:, g], False, 32)
            a = data.float() * torch.exp2(sb.float() - 127).view(m, width // 32).repeat_interleave(
                32, 1
            )
            with true_fp32_matmul():
                out.append(a @ w[g].t())
        return torch.cat(out, dim=1).to(torch.bfloat16)

    def is_valid(
        self,
        o: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        groups: int,
        head_dim: int,
        rope_dim: int,
    ) -> None:
        assert 1 <= o.shape[0] <= MAX_ROWS, "1..8 rows (the op's table)"
        assert o.dim() == 2 and o.shape[1] > 0 and o.shape[1] % (groups * 32) == 0, (
            "o is [M, G * W] with W a positive multiple of 32"
        )
        width = o.shape[1] // groups
        assert weight.dim() == 2 and weight.shape[1] == width, (
            "weight is [G * R, W]: the kernel walks rows of the group width"
        )
        assert weight.shape[0] > 0 and weight.shape[0] % groups == 0, "R rows per group"
        assert weight_scale.dtype == torch.uint8 and weight_scale.shape == (
            weight.shape[0],
            width // 32,
        ), (
            "weight_scale is the per-row 1x32 bytes uint8 [G*R, W/32] (raw UE8M0 bytes: a typed e8m0 tensor would be "
            "decoded twice); a swizzled buffer would be read as row-major"
        )
        assert_scale_range(weight_scale)
        assert cos_sin.dim() == 2 and cos_sin.shape[0] > 0 and cos_sin.shape[1] == rope_dim, (
            "cos_sin is the engine's [P, rope_dim] layout (all cos, then all sin)"
        )
        assert pos.dtype in (torch.int32, torch.int64) and pos.shape == (o.shape[0],)
        assert 0 <= int(pos.min()) and int(pos.max()) < cos_sin.shape[0], (
            "every position has a row of the rotary table"
        )


csa2_lowm_wo_a = Csa2LowMWoA()
