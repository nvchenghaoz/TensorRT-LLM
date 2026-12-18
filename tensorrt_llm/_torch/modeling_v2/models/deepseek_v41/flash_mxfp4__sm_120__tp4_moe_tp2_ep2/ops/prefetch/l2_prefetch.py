# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L2 weight prefetch of a 9..128-row step (``kernels/prefetch/l2_prefetch.py``; the old SM120 stack's
``ops/prefetch``): during a sub-layer's all-reduce, which moves only `[T, hidden]` and leaves DRAM idle, a side stream
issues `prefetch.global.L2` for the weights the model stream reads next. The kernels write nothing, so every output is
unchanged; only L2 hit rates change.

Two ops: `l2_prefetch` (the chunks of a load-time table of weights, `l2_prefetch_table`) and `l2_prefetch_experts`
(the local routed experts a previous step's routing of the layer used most, chosen on the device).
"""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.prefetch import l2_prefetch as _pf


def l2_prefetch_table(tensors: Sequence[torch.Tensor], device) -> torch.Tensor:
    """The int64 `[n, 4]` chunk table of `tensors` (in first-use order) that `l2_prefetch` walks: a setup helper (one
    host-to-device copy, at load). The tensors must stay allocated while the table is used."""
    return _pf.build_table(list(tensors), device)


class L2Prefetch(OpWrapper):
    """Prefetch into L2 every chunk of `table` (`l2_prefetch_table`), 16 CTAs walking the chunks with a grid stride,
    one `prefetch.global.L2` per 128-byte line. Writes nothing; returns None."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4, the attention weights one layer reads at 9..128 rows (~50 MB: the fused Q-A | KV, Q-B | index "
            "Q-B, O-A, O-B, the compressor and their scales)",
            spec=dict(kind="attn"),
        ),
        Cell(
            why="tp4, the router gate weight and bias and the shared expert's padded piece with its 1x128 scales",
            spec=dict(kind="gate"),
        ),
    )
    note = "A hint: no output to compare; the test checks that every byte the table covers is unchanged."

    def __call__(self, table: torch.Tensor) -> None:
        _pf.prefetch(table)

    def reference(self, table: torch.Tensor) -> None:
        """Nothing: a prefetch computes nothing."""
        return None

    def is_valid(self, table: torch.Tensor) -> None:
        assert (
            table.dtype == torch.int64
            and table.dim() == 2
            and table.shape[1] == 4
            and table.is_cuda
        ), "the [n, 4] int64 chunk table of l2_prefetch_table"


class L2PrefetchExperts(OpWrapper):
    """Prefetch into L2 the `n_experts` local experts with the most (token, expert) pairs in `rec[:n_pairs]` (int32
    router ids; ids outside `[e0, e0 + n_local)` are ignored, ties go to the lower id): each expert's slice of every
    tensor of `first` (the first-stage weight and its scales, each `[n_local, ...]` contiguous). Writes nothing;
    returns None."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 at 32 rows (the size it serves): 6 of the rank's 192 experts from 192 recorded picks, the "
            "routed experts' first stage (w31 [192, 2304, 2560] bytes and its scales)",
            spec=dict(t=32, p=6),
        ),
    )
    note = "A hint: no output to compare; the test checks that the experts and the record are unchanged."

    def __call__(
        self,
        rec: torch.Tensor,
        n_pairs: int,
        e0: int,
        first: Sequence[torch.Tensor],
        n_experts: int,
    ) -> None:
        _pf.prefetch_experts(rec, n_pairs, e0, first, n_experts)

    def reference(
        self,
        rec: torch.Tensor,
        n_pairs: int,
        e0: int,
        first: Sequence[torch.Tensor],
        n_experts: int,
    ) -> None:
        """Nothing: a prefetch computes nothing."""
        return None

    def is_valid(
        self,
        rec: torch.Tensor,
        n_pairs: int,
        e0: int,
        first: Sequence[torch.Tensor],
        n_experts: int,
    ) -> None:
        assert rec.dtype == torch.int32 and rec.numel() >= n_pairs, (
            "int32 router ids, n_pairs of them"
        )
        assert len(first) == 2, "the first-stage weight and its scales"
        assert 1 <= len(first) <= 4 and all(
            t.is_contiguous() and t.shape[0] == first[0].shape[0] for t in first
        ), "per-expert tensors [n_local, ...], contiguous (an expert's slice is one span)"


l2_prefetch = L2Prefetch()
l2_prefetch_experts = L2PrefetchExperts()
