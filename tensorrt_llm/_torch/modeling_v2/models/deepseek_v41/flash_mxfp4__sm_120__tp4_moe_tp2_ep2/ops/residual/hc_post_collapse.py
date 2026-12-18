# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stream close of a decode step: the last layer's deferred post update and the final collapse, one launch."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre

from ...kernels.hc_stream import post_collapse


class HcPostCollapse(OpWrapper):
    """`(x_prev [n, d], residual [n, 4, d], post_prev [n, 4], comb_prev [n, 4, 4], pre_mix [n, 4])` -> `[n, d]` bf16:
    `hc_pre(hc_post_mapping(x_prev, residual, post_prev, comb_prev), pre_mix)`, no norm (the model's final norm
    follows).

    The post update is TensorRT-LLM's (`post * x`, then FMAs over the copies) rounded to bf16, the collapse
    `mHC.collapse`'s order (each product rounded, `((p0 + p1) + p2) + p3`, no FMA) rounded to bf16: the bits of
    `hc_post_mapping` followed by the engine's collapse. Grid (n, d / 1024).
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="c1 decode: the last layer's FFN update and the close", spec=dict(n=1, d=5120)),
        Cell(why="c8 decode", spec=dict(n=8, d=5120)),
        Cell(why="c9 decode", spec=dict(n=9, d=5120)),
        Cell(why="c128 decode: the largest graph batch", spec=dict(n=128, d=5120)),
    )
    note = "Two bf16 roundings (the stream, the collapse) of fp32 arithmetic: rare 1-ulp differences from float64."

    def __call__(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> torch.Tensor:
        return post_collapse(x_prev, residual, post_prev, comb_prev, pre_mix)

    def reference(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> torch.Tensor:
        """The family references composed in float64, the stream rounded to bf16 as the kernel rounds it."""
        return hc_pre.reference(
            hc_post_mapping.reference(x_prev, residual, post_prev, comb_prev), pre_mix
        )

    def is_valid(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, (
            "residual is [n, 4, d]: the kernel unrolls 4 copies"
        )
        n, _, d = residual.shape
        assert n > 0, "the kernel does not take an empty grid"
        assert residual.is_cuda and residual.dtype == torch.bfloat16 and residual.stride(2) == 1
        assert x_prev.shape == (n, d) and x_prev.dtype == torch.bfloat16 and x_prev.stride(1) == 1
        assert post_prev.shape == pre_mix.shape == (n, 4) and comb_prev.shape == (n, 4, 4)
        assert post_prev.dtype == comb_prev.dtype == pre_mix.dtype == torch.float32


hc_post_collapse = HcPostCollapse()
