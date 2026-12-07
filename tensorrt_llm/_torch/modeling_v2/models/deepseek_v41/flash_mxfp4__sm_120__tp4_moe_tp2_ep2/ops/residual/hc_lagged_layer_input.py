# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The critical half (K1) of a 1..8-row lagged Hyper-Connections boundary: post update, collapse, RMSNorm."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre

from ...kernels.hc_lagged import TRIGGER_FIRST_MIN_ROWS, lagged_layer_input

SPLIT_MAX_ROWS = (
    8  # rows up to which a boundary splits into K1 (main stream) and its coefficients (side stream)
)
K1_TRIGGER_FIRST_MIN_ROWS = TRIGGER_FIRST_MIN_ROWS


def rms_norm_reference(
    li: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float
) -> torch.Tensor:
    """`li` (the BF16 collapse) normalized in float64 and rounded once to its dtype."""
    x = li.double()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps) * norm_weight.double()
    ).to(li.dtype)


class HcLaggedLayerInput(OpWrapper):
    """`(x_prev [n, d], residual [n, 4, d], post_prev [n, 4], comb_prev [n, 4, 4], pre_mix [n, 4], norm_weight [d])`
    -> `h [n, d]` bf16: `rmsnorm(hc_pre(hc_post_mapping(x_prev, residual, post_prev, comb_prev), pre_mix))`.

    In the lagged wiring a boundary's layer input needs only the post-updated stream and the previous sub-layer's
    `pre`, not this boundary's own mixes, so a decode boundary splits: this op on the main stream, the post update and
    the coefficients (`hc_post_mapping`, `hc_pre_mapping`) on the coefficient stream. One Triton program per row, the
    arithmetic of the engine's fused boundary at BigFuse width 512 (the bits of its layer input). `pdl`: launch with
    the programmatic attribute and wait for the predecessor before reading anything but the norm weight;
    `trigger_first` (with `pdl`, from `K1_TRIGGER_FIRST_MIN_ROWS` rows): release the dependents before that wait, so a
    successor must read nothing produced upstream before its own wait.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="c1 decode: the FFN boundary of one row", spec=dict(n=1, d=5120)),
        Cell(why="c2 decode: the FFN boundary of two rows", spec=dict(n=2, d=5120)),
        Cell(
            why="c4 decode: the attention boundary, PDL with trigger first (its first row count)",
            spec=dict(n=4, d=5120, pdl=True, trigger_first=True),
        ),
        Cell(
            why="c8 decode: the attention boundary at the split's largest row count, PDL with trigger first",
            spec=dict(n=8, d=5120, pdl=True, trigger_first=True),
        ),
        Cell(
            why="c8 decode: the FFN boundary at the split's largest row count",
            spec=dict(n=8, d=5120),
        ),
    )
    note = """
    FP32 post update (`post * x`, then FMAs over the four copies) rounded to bf16, the collapse as FMAs from 0 rounded
    to bf16, the norm's sum of squares in BigFuse's thread / warp order and `rsqrt.approx`: the stream and the collapse
    agree with the float64 reference up to rare 1-ulp bf16 roundings, the norm by the reordered sum of squares.
    The kernel is JIT-compiled on first use per (pdl, trigger first) variant.
    """

    def __call__(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        pdl: bool = False,
        trigger_first: bool = False,
    ) -> torch.Tensor:
        return lagged_layer_input(
            x_prev,
            residual,
            post_prev,
            comb_prev,
            pre_mix,
            norm_weight,
            norm_eps,
            pdl,
            trigger_first,
        )

    def reference(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        pdl: bool = False,
        trigger_first: bool = False,
    ) -> torch.Tensor:
        """The family references composed in float64, rounded where the kernel rounds (the stream, the collapse)."""
        cur = hc_post_mapping.reference(x_prev, residual, post_prev, comb_prev)
        return rms_norm_reference(hc_pre.reference(cur, pre_mix), norm_weight, norm_eps)

    def is_valid(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        pdl: bool = False,
        trigger_first: bool = False,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, (
            "residual is [n, 4, d]: the kernel unrolls 4 copies"
        )
        n, _, d = residual.shape
        assert 0 < n <= SPLIT_MAX_ROWS, "the split boundary's rows (one program per row)"
        assert d % 8 == 0, "8-element chunks"
        assert x_prev.shape == (n, d) and x_prev.dtype == residual.dtype == torch.bfloat16
        assert post_prev.shape == pre_mix.shape == (n, 4) and comb_prev.shape == (n, 4, 4)
        assert post_prev.dtype == comb_prev.dtype == pre_mix.dtype == torch.float32
        assert norm_weight.shape == (d,) and norm_weight.dtype == torch.bfloat16
        # the kernel indexes rows with fixed strides (`tok * 4`, `tok * 16`, `tok * 4 * d`)
        for t in (x_prev, residual, post_prev, comb_prev, pre_mix, norm_weight):
            assert t.is_cuda and t.is_contiguous(), "contiguous CUDA tensors"


hc_lagged_layer_input = HcLaggedLayerInput()
