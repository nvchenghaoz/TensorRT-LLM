# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-key CSA2 decode indexer: each tensor-parallel rank scores 1/tp of every decode row's keys, the ranks exchange
their per-row top-k with its scores, and every rank merges them.

Ported from the old SM120 stack (`ops/indexer/splitkey.py`, `scores.py`, the split-key route of
`csa2/indexer_sm120.py`). With few decode rows the row split leaves most ranks idle, and every rank scoring every key
makes a long context cost the full key range per rank. Here every rank keeps every row and takes its share of the
source columns (the logical positions `[0, max_positions)`, or a candidate consumer's published candidate columns),
dealt in tiles of 64: tile `t` belongs to rank `t % tp`, so any visible prefix splits evenly and each rank's visible
columns are a prefix of its own.

`csa2_indexer_splitkey` (per rank): the paged FP32 scores of its columns (`kernels/csa2_paged_scores`, the same
per-key arithmetic as unsplit, so the same values), the exact CuTe DSL radix-filter decode Top-K of each row over
its columns below the row's limit (`cute_topk`, the old stack's `small_decode_select`), and the pack
(`kernels/csa2_splitkey_pack`): the selected positions and their FP32 score bits, int32 `[b, 2 * top_k]` (unselected
or -inf entries are position -1, score -inf). The target all-gathers the packs in rank order.
`csa2_indexer_splitkey_merge` (every rank, on the same gathered bytes): unpack the `tp * top_k` candidates of each
row, the exact CuTe DSL radix Top-K over them, the shared mapped finalize (ascending positions of the finite
selections, -1 padding). The global top-k set is the top-k of the union of the per-rank top-k sets, so
the merge selects the set one rank scoring every key selects; ties at the k-th score may resolve differently, as
between any two exact Top-K launches. Every shape is a host integer of `(b, tp, width, top_k)`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.csa2_paged_scores import (
    INDEX_PAGE_ROWS,
    INDEX_ROW_BYTES,
    paged_decode_scores,
    paged_operands_aligned,
    split_columns,
    split_lengths,
    split_width,
)
from ...kernels.csa2_splitkey_pack import pack, unpack
from .csa2_indexer_rowpar import cute_topk, reference_row_scores
from .csa2_indexer_sm120 import _dequant_queries

SPLITKEY_MAX_ROWS = (
    8  # the generation steps of 1..8 rows take the key split (the c1..c8 decode graphs)
)


def splitkey_fits(width: int, tp: int, topk: int) -> bool:
    """Whether a layer of `width` source columns (its position bound, or a consumer's candidate width) can split over
    `tp` ranks: every rank's share holds at least `topk` columns. A load-time predicate (host integers only)."""
    return split_width(int(width), int(tp)) >= int(topk)


def _source_scores(qf, w, visible, rid, index_pool, table, ratio, max_positions, t, cands, width):
    """Reference: fp32 `[width]` scores of step row `t` over the source columns (logical positions, or the candidate
    positions of `cands`), -inf where a position is not visible, not backed or past the row's limit."""
    row = reference_row_scores(qf, w, visible, rid, index_pool, table, ratio, max_positions, t)
    length, dev = row.shape[0], row.device
    if cands is None:
        out = torch.full((width,), float("-inf"), device=dev)
        out[:length] = row
        return out
    pos = cands[0][t].long()
    ok = (pos >= 0) & (pos < length)
    vals = row[pos.clamp(0, max(length - 1, 0))] if length else torch.zeros(width, device=dev)
    return torch.where(ok, vals, torch.tensor(float("-inf"), device=dev))


class Csa2IndexerSplitkey(OpWrapper):
    """One rank's share of a split-key decode: `pack` int32 `[n, 2 * topk]`, row `t` this rank's best `topk` finite
    source columns among its columns below the row's limit, as their positions (logical positions, or `cands`
    positions) then their FP32 score bits (unused entries -1 / -inf). The target all-gathers the packs in rank order
    and merges them with `csa2_indexer_splitkey_merge`.

    Inputs as `csa2_indexer_rowpar`; `cands` (a candidate consumer) is the source's full publication `(positions [n,
    cw], block ids, counts [n, 1])`: the source columns are the candidate columns, each row limited to its leading
    `counts`. CUDA-graph safe."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c1 decode, ratio 1 (the unpooled layers' indexers), rank by rank of 4",
            spec=dict(ratio=1, rows=1),
        ),
        Cell(why="c4 decode, ratio 2 (layers 2-19), rank by rank of 4", spec=dict(ratio=2, rows=4)),
        Cell(why="c8 decode, ratio 1, rank by rank of 4", spec=dict(ratio=1, rows=8)),
        Cell(why="c8 decode, ratio 2, rank by rank of 4", spec=dict(ratio=2, rows=8)),
        Cell(
            why="c4 decode, the candidate consumer (layer 24) over its source's full publication, rank by rank of 4",
            spec=dict(ratio=1, rows=4, consumer=True),
        ),
    )
    note = """
    The scores are the dense path's FP32 per-key computation, so each rank's picks agree with the dense fp32
    reference of its columns up to near-ties at the k-th score. Allocates its pack, the scores `[n, width / tp]` and
    the radix Top-K's scratch per call; syncs nothing.
    """

    def __call__(
        self, q, w: torch.Tensor, visible: torch.Tensor, rid: torch.Tensor, index_pool: torch.Tensor,
        table: torch.Tensor, ratio: int, topk: int, max_positions: int, tp: int, rank: int,
        cands: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:  # fmt: skip
        data, scale = q
        n, dev = data.shape[0], data.device
        positions = cands[0] if cands is not None else None
        width = positions.shape[1] if cands is not None else max_positions
        lengths = torch.empty(n, dtype=torch.int32, device=dev)
        scores = paged_decode_scores(
            data, scale, w, index_pool.view(-1, INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES), table, rid, visible,
            128 // ratio, max_positions, width, 0, n, positions=positions, lengths=lengths, split=(tp, rank),
            limits=cands[2].view(-1) if cands is not None else None,
        )  # fmt: skip
        local = cute_topk(scores, lengths, torch.empty((n, topk), dtype=torch.int32, device=dev))
        return pack(scores, local, tp, rank, width, positions, 0)

    def reference(
        self,
        q,
        w,
        visible,
        rid,
        index_pool,
        table,
        ratio,
        topk,
        max_positions,
        tp,
        rank,
        cands=None,
    ) -> torch.Tensor:
        """Dense fp32 scores of every row over its source columns (csa2_indexer_rowpar's reference scores), this rank's
        columns of them below the row's limit (`split_lengths`), the best `topk` finite ones packed in ascending
        position order (then -1 / -inf)."""
        qf = _dequant_queries(q)
        n, dev = qf.shape[0], qf.device
        width = cands[0].shape[1] if cands is not None else max_positions
        sw = split_width(width, tp)
        source = split_columns(torch.arange(sw, device=dev), tp, rank)
        inside = source < width
        limits = (
            cands[2].reshape(-1) if cands is not None else visible.long().clamp(max=max_positions)
        )
        lens = split_lengths(limits, width, tp, rank)
        out = torch.full((n, 2 * topk), -1, dtype=torch.int32, device=dev)
        out[:, topk:] = torch.tensor(float("-inf")).view(torch.int32).item()
        for t in range(n):
            full = _source_scores(
                qf, w, visible, rid, index_pool, table, ratio, max_positions, t, cands, width
            )
            mine = torch.where(
                inside, full[source.clamp(max=width - 1)], torch.tensor(float("-inf"), device=dev)
            )
            mine = mine[: int(lens[t])]
            top = mine.topk(min(topk, mine.shape[0]))
            keep = top.indices[top.values > float("-inf")]
            src = source[keep]
            pos = cands[0][t].long()[src] if cands is not None else src
            order = pos.argsort()
            k = keep.numel()
            out[t, :k] = pos[order].int()
            out[t, topk : topk + k] = mine[keep][order].view(torch.int32)
        return out

    def is_valid(
        self,
        q,
        w,
        visible,
        rid,
        index_pool,
        table,
        ratio,
        topk,
        max_positions,
        tp,
        rank,
        cands=None,
    ) -> None:
        data, scale = q
        assert (
            data.dtype in (torch.int8, torch.uint8) and data.dim() == 3 and data.shape[2] == 64
        ), "packed index queries: int8 [n, h, 64] E2M1 data"
        n, heads = data.shape[:2]
        assert (
            data.is_contiguous() and scale.numel() == n * heads * 4 and scale.dtype == torch.uint8
        )
        assert (
            1 <= heads <= 64
            and w.shape == (n, heads)
            and w.dtype == torch.float32
            and w.stride(1) == 1
        )
        for t in (visible, rid):
            assert t.shape == (n,) and t.dtype in (torch.int32, torch.int64) and t.stride(0) == 1
        assert ratio in (1, 2) and index_pool.dtype == torch.uint8
        assert index_pool.numel() % (INDEX_PAGE_ROWS * INDEX_ROW_BYTES) == 0
        assert paged_operands_aligned(
            data, index_pool.view(-1, INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES)
        )
        assert table.dim() == 2 and table.dtype in (torch.int32, torch.int64)
        assert table.shape[1] <= 1 or table.stride(1) == 1
        assert 1 <= tp and 0 <= rank < tp and 1 <= n
        width = cands[0].shape[1] if cands is not None else max_positions
        assert 0 < topk <= 2048 and splitkey_fits(width, tp, topk), (
            "every rank's share holds top-k columns"
        )
        if cands is not None:
            pos_c, _, counts = cands
            assert (
                pos_c.dtype == torch.int32
                and pos_c.dim() == 2
                and pos_c.shape[0] == n
                and pos_c.stride(1) == 1
            )
            assert counts.dtype == torch.int32 and counts.numel() == n and counts.is_contiguous()


class Csa2IndexerSplitkeyMerge(OpWrapper):
    """`(full [tp * n, 2 * topk], tp, topk)` -> int32 `[n, topk]`: the rank-order gathered packs of
    `csa2_indexer_splitkey`, unpacked to each row's `tp * topk` candidates, the best `topk` finite ones by score, as
    positions ascending, -1 padded (the CSA2 output contract)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="c1 decode: one row's packs of 4 ranks", spec=dict(rows=1, tp=4)),
        Cell(
            why="c8 decode: eight rows' packs of 4 ranks, some short rows",
            spec=dict(rows=8, tp=4, short=True),
        ),
    )
    note = "Selection and bit moves only: exact up to ties at the k-th score. Allocates its outputs; syncs nothing."

    def __call__(self, full: torch.Tensor, tp: int, topk: int) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import finalize_selection_

        scores, positions = unpack(full, tp, topk)
        n, width = scores.shape
        lengths = torch.full((n,), width, dtype=torch.int32, device=full.device)
        out = cute_topk(
            scores, lengths, torch.empty((n, topk), dtype=torch.int32, device=full.device)
        )
        return finalize_selection_(out, width, scores=scores, positions=positions)

    def reference(self, full: torch.Tensor, tp: int, topk: int) -> torch.Tensor:
        """Stable sort of the unpacked candidates by score, the first `topk` finite ones, positions ascending."""
        n = full.shape[0] // tp
        view = full.view(tp, n, 2, topk).permute(1, 2, 0, 3)  # [n, 2, tp, k]
        positions = view[:, 0].reshape(n, tp * topk).long()
        scores = view[:, 1].reshape(n, tp * topk).contiguous().view(torch.float32)
        out = torch.full((n, topk), -1, dtype=torch.int32, device=full.device)
        for t in range(n):
            order = torch.sort(scores[t], descending=True, stable=True).indices[:topk]
            keep = order[scores[t][order] > float("-inf")]
            pick = positions[t][keep].sort().values
            out[t, : pick.numel()] = pick.int()
        return out

    def is_valid(self, full: torch.Tensor, tp: int, topk: int) -> None:
        assert full.dtype == torch.int32 and full.dim() == 2 and full.is_contiguous()
        assert tp >= 1 and full.shape[0] % tp == 0 and full.shape[0] > 0, (
            "the rank-order packs of every rank"
        )
        assert full.shape[1] == 2 * topk and 0 < topk <= 2048


csa2_indexer_splitkey = Csa2IndexerSplitkey()
csa2_indexer_splitkey_merge = Csa2IndexerSplitkeyMerge()
