# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode boundary's post update, lagged collapse and RMSNorm (no coefficients), for 9..128 rows."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre

from ...kernels.hc_stream import hc_post, hc_pre_norm, post_norm_rows, post_norm_split, split_cfg
from .hc_lagged_layer_input import rms_norm_reference

SPLIT_FORM_MAX_ROWS = (
    64  # up to here the split-row kernel (grid (n, S), the row's last CTA runs the norm)
)
ROWS_FORM_MIN_ROWS = (
    128  # from here one program per row; in between the post update and the norm launch apart
)


def hc_counters(max_rows: int, device) -> torch.Tensor:
    """The split-row form's arrival counters: int32 `[max_rows]` zeros (a setup helper, called once at load, never
    under graph capture). The kernel leaves them zero after every launch; only one stream may use one buffer."""
    return torch.zeros(max_rows, dtype=torch.int32, device=device)


class HcPostNorm(OpWrapper):
    """`(x_prev [n, d], residual [n, 4, d], post_prev [n, 4], comb_prev [n, 4, 4], pre_mix [n, 4], norm_weight [d])`
    -> `(residual_cur [n, 4, d], h [n, d])` bf16: `residual_cur = hc_post_mapping(x_prev, residual, post_prev,
    comb_prev)`, `h = rmsnorm(hc_pre(residual_cur, pre_mix))`.

    The main-stream half of a decode boundary; this boundary's own mixes come from `hc_mixes_split` of `residual_cur`
    on the coefficient stream. The op picks the launch form by `n`: the split-row kernel up to `SPLIT_FORM_MAX_ROWS`
    rows (S = 10 CTAs a row up to 16 rows, else 5; each CTA writes its columns of the stream and of the bf16 collapse,
    then one acq_rel arrival on the row's counter in `counters`, and the last arriver runs the norm and resets it),
    `hc_post` then `hc_pre_norm` below `ROWS_FORM_MIN_ROWS`, one 16-warp program per row from there. Every form runs
    the same per-element operations: the same bits. With `pdl` the split form releases its PDL dependents at entry
    (it never waits itself: its predecessor is the all-reduce), so a successor must wait before reading `h`.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c9 decode: the first row count past the 1..8 split boundary (split form, S = 10)",
            spec=dict(n=9, d=5120),
        ),
        Cell(
            why="c16 decode: the split form's last S = 10 row count, PDL trigger at entry",
            spec=dict(n=16, d=5120, pdl=True),
        ),
        Cell(why="c17 decode: the split form at S = 5", spec=dict(n=17, d=5120)),
        Cell(
            why="c64 decode: the split form's largest row count", spec=dict(n=64, d=5120, pdl=True)
        ),
        Cell(why="65 rows: the two-launch form's first row count", spec=dict(n=65, d=5120)),
        Cell(why="100 rows: a two-launch decode batch", spec=dict(n=100, d=5120)),
        Cell(why="c128 decode: the one-program-per-row form", spec=dict(n=128, d=5120)),
    )
    note = """
    The stream is TensorRT-LLM's post update (`post * x`, then FMAs over the copies; bitwise `hc_post_mapping`), the
    collapse FMAs from 0 rounded to bf16, the norm `rsqrt.approx(fma(sumsq, rcp.approx(d), eps))` with a Triton-tree
    sum of squares (a reordered sum against the engine's boundary: rare 1-ulp bf16 differences in `h`). Kernels are
    JIT-compiled on first use per form; the engine's eager warm-up at every graph batch size compiles them.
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
        counters: torch.Tensor,
        pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, _, d = residual.shape
        if n <= SPLIT_FORM_MAX_ROWS and split_cfg(n, d) is not None:
            return post_norm_split(
                x_prev,
                residual,
                post_prev,
                comb_prev,
                pre_mix,
                norm_weight,
                norm_eps,
                counters,
                pdl,
            )
        if n < ROWS_FORM_MIN_ROWS:
            cur = hc_post(x_prev, residual, post_prev, comb_prev)
            return cur, hc_pre_norm(cur, pre_mix, norm_weight, norm_eps)
        return post_norm_rows(
            x_prev, residual, post_prev, comb_prev, pre_mix, norm_weight, norm_eps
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
        counters: torch.Tensor,
        pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The family references composed in float64, rounded where the kernel rounds (the stream, the collapse)."""
        cur = hc_post_mapping.reference(x_prev, residual, post_prev, comb_prev)
        return cur, rms_norm_reference(hc_pre.reference(cur, pre_mix), norm_weight, norm_eps)

    def is_valid(
        self,
        x_prev: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        counters: torch.Tensor,
        pdl: bool = False,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, (
            "residual is [n, 4, d]: the kernels unroll 4 copies"
        )
        n, _, d = residual.shape
        assert n > 0, "the kernels do not take an empty grid"
        assert residual.is_cuda and residual.dtype == torch.bfloat16 and residual.stride(2) == 1
        assert x_prev.shape == (n, d) and x_prev.dtype == torch.bfloat16 and x_prev.stride(1) == 1
        assert post_prev.shape == pre_mix.shape == (n, 4) and comb_prev.shape == (n, 4, 4)
        assert post_prev.dtype == comb_prev.dtype == pre_mix.dtype == torch.float32
        assert (
            norm_weight.shape == (d,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
        )
        if n <= SPLIT_FORM_MAX_ROWS and split_cfg(n, d) is not None:
            # a counter left non-zero (or shared with another stream) would make the wrong CTA run the norm
            assert (
                counters.dtype == torch.int32 and counters.is_contiguous() and counters.numel() >= n
            )


hc_post_norm = HcPostNorm()
