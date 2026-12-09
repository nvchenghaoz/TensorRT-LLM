# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer input of a resolved Hyper-Connections stream: lagged collapse and RMSNorm in one launch."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre

from ...kernels.hc_stream import hc_pre_norm as _hc_pre_norm
from .hc_lagged_layer_input import rms_norm_reference


class HcPreNorm(OpWrapper):
    """`(residual [n, 4, d], pre_mix [n, 4], norm_weight [d])` -> `h [n, d]` bf16: `rmsnorm(hc_pre(residual,
    pre_mix))`, the collapse rounded to bf16 before the norm.

    A boundary whose stream has no pending post update (the Engram layers rewrite the materialized stream before
    their attention boundary); its own mixes come from `hc_mixes_split` of the same stream on the coefficient stream.
    One 16-warp program per row.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c9 decode: an Engram layer's attention boundary past the 1..8 rows",
            spec=dict(n=9, d=5120),
        ),
        Cell(why="c64 decode: an Engram layer's attention boundary", spec=dict(n=64, d=5120)),
        Cell(
            why="c128 decode: an Engram layer's attention boundary at the largest graph batch",
            spec=dict(n=128, d=5120),
        ),
    )
    note = """
    The collapse is FMAs from 0 in copy order rounded to bf16; the norm is `rsqrt.approx(fma(sumsq, rcp.approx(d),
    eps))` over a Triton-tree sum of squares and `bf16((x * r) * w)`: rare 1-ulp bf16 differences from the float64
    reference.
    """

    def __call__(
        self,
        residual: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        return _hc_pre_norm(residual, pre_mix, norm_weight, norm_eps)

    def reference(
        self,
        residual: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        """`hc_pre`'s float64 reference rounded to bf16, normalized in float64."""
        return rms_norm_reference(hc_pre.reference(residual, pre_mix), norm_weight, norm_eps)

    def is_valid(
        self,
        residual: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, (
            "residual is [n, 4, d]: the kernel unrolls 4 copies"
        )
        n, _, d = residual.shape
        assert n > 0, "the kernel does not take an empty grid"
        assert residual.is_cuda and residual.dtype == torch.bfloat16 and residual.stride(2) == 1
        assert pre_mix.shape == (n, 4) and pre_mix.dtype == torch.float32
        assert (
            norm_weight.shape == (d,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
        )


hc_pre_norm = HcPreNorm()
