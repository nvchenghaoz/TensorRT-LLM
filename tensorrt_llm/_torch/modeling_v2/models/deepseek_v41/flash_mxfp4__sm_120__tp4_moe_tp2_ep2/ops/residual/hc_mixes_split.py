# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Hyper-Connections boundary's own mixes (pre, post, Sinkhorn comb) of a materialized stream, for a side stream."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mixes import hc_mixes

from ...kernels.hc_mixes import NMIX, NPAD, split_weight
from ...kernels.hc_mixes import hc_mixes as _hc_mixes


def hc_mixes_weight(hc_fn: torch.Tensor) -> torch.Tensor:
    """`hc_fn [24, 4 * d]` fp32 -> `[3, 4 * d, 32]` bf16: its exact 3-way bf16 split (hi, mid, lo; columns 24..31
    zero), the weight `hc_mixes_split` reads. A setup helper, called once per boundary at load."""
    return split_weight(hc_fn)


class HcMixesSplit(OpWrapper):
    """`(residual [n, 4, d], fn_split, hc_scale [3], hc_base [24])` -> `(pre [n, 4], post [n, 4], comb [n, 4, 4])`
    fp32: the family `hc_mixes` of `residual` with the weight `fn_split = hc_mixes_weight(hc_fn)`.

    Two launches. The front reads the stream once in bf16 and forms `residual @ hc_fn^T` and the sum of squares in
    fp32 with tensor-core dots of the three exact bf16 parts of `hc_fn` (every product exact, only the fp32
    accumulation rounds), split over K into partials; the tail (16 lanes a row) sums the partials in a fixed order,
    applies the RMS scale, the affines, the sigmoids and the row softmax, and runs the Sinkhorn with `div_rn`
    divisions. `pdl` (at most `TAIL_PDL_MAX_T` rows): the front releases the tail, which waits for it first thing.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="c1 decode: one row, PDL front -> tail", spec=dict(n=1, d=5120, pdl=True)),
        Cell(why="c8 decode, PDL front -> tail", spec=dict(n=8, d=5120, pdl=True)),
        Cell(
            why="c9 decode: the first row count of the 9..128 boundaries",
            spec=dict(n=9, d=5120, pdl=True),
        ),
        Cell(why="c32 decode: the PDL tail's largest row count", spec=dict(n=32, d=5120, pdl=True)),
        Cell(why="33 rows: past the PDL tail (plain launches)", spec=dict(n=33, d=5120, pdl=True)),
        Cell(why="c128 decode: the largest graph batch", spec=dict(n=128, d=5120)),
    )
    note = """
    The mixer product is fp32-accurate (exact bf16 x bf16 products, fp32 accumulation in a split-K order), `exp` is
    libdevice's and every division `div_rn`: a reordered transcription of the reference, about 1e-6 relative on pre /
    post and 1e-5 on comb. The engine's own boundary differs from both by its fast-math `__expf` and approximate
    reciprocals.
    """

    def __call__(
        self,
        residual: torch.Tensor,
        fn_split: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        sinkhorn_iters: int,
        hc_eps: float,
        post_mult: float,
        pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_mixes(
            residual, fn_split, hc_scale, hc_base, rms_eps, sinkhorn_iters, hc_eps, post_mult, pdl
        )

    def reference(
        self,
        residual: torch.Tensor,
        fn_split: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        sinkhorn_iters: int,
        hc_eps: float,
        post_mult: float,
        pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The family `hc_mixes` float64 reference on `hc_fn` rebuilt from its split (the parts add up exactly)."""
        fn = (
            (fn_split[0].float() + fn_split[1].float() + fn_split[2].float())[:, :NMIX]
            .t()
            .contiguous()
        )
        return hc_mixes.reference(
            residual, fn, hc_scale, hc_base, 4, sinkhorn_iters, rms_eps, hc_eps
        )

    def is_valid(
        self,
        residual: torch.Tensor,
        fn_split: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        sinkhorn_iters: int,
        hc_eps: float,
        post_mult: float,
        pdl: bool = False,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, (
            "residual is [n, 4, d]: 24 mixes of 4 copies"
        )
        n, _, d = residual.shape
        assert n > 0, "the kernels do not take an empty grid"
        assert residual.is_cuda and residual.dtype == torch.bfloat16
        assert residual.stride(2) == 1 and residual.stride(1) == d, (
            "each row's 4 * d stream contiguous"
        )
        assert (4 * d) % 256 == 0, "whole K tiles of every split"
        assert (
            fn_split.shape == (3, 4 * d, NPAD)
            and fn_split.dtype == torch.bfloat16
            and fn_split.is_contiguous()
        )
        for t, size in ((hc_scale, 3), (hc_base, NMIX)):
            assert t.shape == (size,) and t.dtype == torch.float32 and t.is_contiguous()
        assert sinkhorn_iters >= 1, "zero iterations would still run the first normalization"
        assert post_mult == 2.0, "the reference fixes the post scale at 2"


hc_mixes_split = HcMixesSplit()
