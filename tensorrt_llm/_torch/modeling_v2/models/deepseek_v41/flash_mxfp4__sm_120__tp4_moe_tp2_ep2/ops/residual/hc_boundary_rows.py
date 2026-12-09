# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One row chunk of the generic lagged Hyper-Connections boundary of a prefill-sized step, for the row-chunk pipeline
that overlaps a sub-layer's all-reduce with the next boundary (`_Layer._boundary_pipelined`; the old SM120 stack's
`ops/mhc/ar_pipeline.py`).

The kernels are the generic boundary's (`hc_post_mapping` then `hc_pre_mapping`): `trtllm::mhc_post_mapping` writes
the chunk's post-updated rows straight into the boundary's full residual output, and the engine's pre-mapping runner
(the mixer GEMM, then `mhc_big_fuse`) computes the chunk's mixes and layer input at the tactic the engine's autotuner
holds for the whole boundary's row count, copied into the full outputs. Both are row-local, so the chunks together are
the unchunked boundary's outputs bit for bit.
"""

from __future__ import annotations

from typing import Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (
    hc_pre_mapping,
)
from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcPreMappingRunner, _get_pre_mapping_runner


class HcBoundaryRows(OpWrapper):
    """Rows `[a, b)` of the lagged boundary of `n` rows into the boundary's full outputs `out = (residual_cur
    [n, hc, d] bf16, pre [n, hc], post [n, hc], comb [n, hc, hc] fp32, h [n, d] bf16)`:

        residual_cur[a:b] = hc_post_mapping(y, residual[a:b], post_prev[a:b], comb_prev[a:b])
        pre, post, comb, h [a:b] = hc_pre_mapping(residual_cur[a:b], pre_mix[a:b], ...)

    `y` bf16 `[b - a, d]` is the chunk's all-reduced sub-layer output; `residual`, `post_prev`, `comb_prev`, `pre_mix`
    are the whole boundary's inputs (`n` rows); the mixer operands as `hc_pre_mapping` takes them. Returns the five
    `[a:b]` views of `out` it wrote.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 prefill, 4096 rows (the smallest pipelined boundary, four chunks of 1024): the first chunk",
            spec=dict(n=4096, rows=(0, 1024)),
        ),
        Cell(
            why="tp4 prefill, 5000 rows (five chunks, 1024-row starts): the short last chunk",
            spec=dict(n=5000, rows=(4096, 5000)),
        ),
        Cell(
            why="tp4 prefill, a full 8192-row chunk (eight chunks): a middle chunk",
            spec=dict(n=8192, rows=(3072, 4096)),
        ),
    )
    note = """
    The kernels are `hc_post_mapping`'s and `hc_pre_mapping`'s at the whole boundary's tactic, so the bands are theirs:
    the mixes at the fp32 FMA tactic (the fallback a test without an autotuning pass holds) against float64, the
    post-updated stream within 2 bf16 units, and the layer input of the kernel's own stream within 3 units.
    """

    def __call__(
        self,
        y: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        rows: Tuple[int, int],
        out: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, ...]:
        a, b = rows
        m = b - a
        n, _, d = residual.shape
        res_cur, pre, post, comb, h = out
        torch.ops.trtllm.mhc_post_mapping(
            residual[a:b], y, post_prev[a:b], comb_prev[a:b], res_cur[a:b], m, d
        )
        runner = _get_pre_mapping_runner(
            n=hc_mult,
            hidden_size=d,
            rms_eps=rms_eps,
            hc_pre_eps=hc_eps,
            hc_sinkhorn_eps=hc_eps,
            hc_post_mult_value=post_mult,
            sinkhorn_repeat=sinkhorn_iters,
        )
        # The tactic the autotuner holds for the whole boundary (looked up by its row count, as `hc_pre_mapping`
        # looks it up), so every chunk runs the unchunked boundary's kernels.
        _, tactic = AutoTuner.get().choose_one(
            "trtllm::mhc_pre_mapping",
            [runner],
            MhcPreMappingRunner.tuning_config,
            [res_cur.view(n, hc_mult * d), hc_fn, res_cur, hc_scale, hc_base],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix,
        )
        chunk = res_cur[a:b]
        c_post, c_comb, c_h, c_pre = runner(
            inputs=[chunk.view(m, hc_mult * d), hc_fn, chunk, hc_scale, hc_base],
            tactic=tactic,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=pre_mix[a:b],
        )
        post[a:b].copy_(c_post)
        comb[a:b].copy_(c_comb.view(m, hc_mult, hc_mult))
        h[a:b].copy_(c_h)
        pre[a:b].copy_(c_pre)
        return res_cur[a:b], pre[a:b], post[a:b], comb[a:b], h[a:b]

    def reference(
        self,
        y: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        rows: Tuple[int, int],
        out: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, ...]:
        """`hc_post_mapping.reference` then `hc_pre_mapping.reference` on rows `[a, b)` (float64 entries); `out` is
        neither read nor written."""
        a, b = rows
        res_cur = hc_post_mapping.reference(y, residual[a:b], post_prev[a:b], comb_prev[a:b])
        pre, post, comb, h = hc_pre_mapping.reference(
            res_cur, pre_mix[a:b], hc_fn, hc_scale, hc_base, norm_weight, hc_mult, sinkhorn_iters, rms_eps,
            norm_eps, hc_eps, post_mult,
        )  # fmt: skip
        return res_cur, pre, post, comb, h

    def is_valid(
        self,
        y: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        rows: Tuple[int, int],
        out: Tuple[torch.Tensor, ...],
    ) -> None:
        a, b = rows
        n, hc, d = residual.shape
        assert 0 <= a < b <= n and y.shape == (b - a, d), (
            "y holds the chunk's rows of the sub-layer output"
        )
        res_cur, pre, post, comb, h = out
        # The kernels write through raw row pointers: a strided output would be written as if contiguous.
        assert res_cur.shape == residual.shape and res_cur.is_contiguous()
        assert (
            pre.shape == post.shape == (n, hc) and comb.shape == (n, hc, hc) and h.shape == (n, d)
        )
        assert all(t.is_contiguous() for t in (pre, post, comb, h))
        hc_post_mapping.is_valid(y, residual[a:b], post_prev[a:b], comb_prev[a:b])
        hc_pre_mapping.is_valid(
            residual, pre_mix, hc_fn, hc_scale, hc_base, norm_weight, hc_mult, sinkhorn_iters, rms_eps, norm_eps,
            hc_eps, post_mult,
        )  # fmt: skip


hc_boundary_rows = HcBoundaryRows()
