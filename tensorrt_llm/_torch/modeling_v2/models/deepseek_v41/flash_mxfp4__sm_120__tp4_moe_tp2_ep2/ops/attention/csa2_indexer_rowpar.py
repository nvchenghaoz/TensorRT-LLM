# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-parallel CSA2 decode indexer: each tensor-parallel rank scores and selects its share of a generation step's
rows straight from the paged index keys.

Ported from the old SM120 stack (`ops/indexer/rowpar.py`, `scores.py`, the row-parallel route of
`csa2/indexer_sm120.py`). The index queries, head weights and keys are replicated on every attention-TP rank, so the
decode rows split freely: with `b` rows and `m = ceil(b / tp)`, rank `r` scores rows `[r * m, r * m + m)` clipped to
`b` (its `live` rows) and selects them; the target all-gathers the int32 `[m, top_k]` selections in rank order and
keeps the first `b` rows, so every rank holds the same `[b, top_k]`. Every shape is a host integer of `(b, tp, rank)`:
a CUDA graph replays exactly its captured shapes, and the all-gather is equal-sized.

Per rank, in order: the paged FP4 scores of its rows (`kernels/csa2_paged_scores`, one Triton launch: FP32
`sum_h relu(q_h . k) * w_h` over logical positions `[0, max_positions)`, or a candidate consumer's published
candidate columns, -inf where a position is not visible or not backed), for the candidate source its block
publication (the shared `candidate_block_max_`, the CUDA radix `indexer_topk_prefill` of the blocks and
`expand_candidates_`, as the shared indexer publishes), the exact CUDA radix decode Top-K (`indexer_topk_decode`,
split over up to 10 CTAs a row on long rows) and the finalize: dense rows keep their finite selections ascending
(`finalize_dense`, one Triton launch), a consumer maps its selected candidate columns to positions (the shared
`map_selection_`). With `tp = 1` one rank scores every row: the candidate source at 1..8 rows, whose publication
the split-key consumer then reads in full on every rank.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.csa2_paged_scores import (
    INDEX_PAGE_ROWS,
    INDEX_ROW_BYTES,
    finalize_dense,
    paged_decode_scores,
    paged_operands_aligned,
)
from .csa2_indexer_sm120 import _dequant_queries, _ref_candidates, _request_keys

ROWPAR_MAX_ROWS = (
    128  # the generation steps of 9..128 rows take the row split (the c16..c128 decode graphs)
)
_SPARSE_BLOCK = 8  # the candidate publication's sparse block (as csa2_indexer_sm120)
_RADIX_SPLITS = 10  # the CUDA radix decode Top-K splits a long row over at most this many CTAs


def row_split(b: int, tp: int, rank: int) -> Tuple[int, int, int]:
    """`(m, first, live)`: rows per rank, this rank's first row and how many of its rows are below `b`."""
    m = -(-b // tp)
    first = rank * m
    return m, first, max(0, min(m, b - first))


def publication_width(want_cand: Tuple[int, int]) -> int:
    """Candidate columns per row of the source's publication: `blocks * block` rounded up to 32 (four sparse blocks of
    8), as csa2_indexer_sm120 publishes."""
    block, nblocks = want_cand
    return -(-(nblocks * block) // (4 * _SPARSE_BLOCK)) * 4 * _SPARSE_BLOCK


def radix_topk(scores: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The exact CUDA radix decode Top-K of FP32 `scores` [rows, width] over each row's leading `lengths` columns
    into `out` [rows, k] (unordered columns, -1 tail on short rows), with its split-work scratch."""
    rows, k = out.shape
    aux_i = torch.empty((rows, _RADIX_SPLITS, k), dtype=torch.int32, device=out.device)
    aux_l = torch.empty((rows, _RADIX_SPLITS, k), dtype=torch.float32, device=out.device)
    torch.ops.trtllm.indexer_topk_decode(scores, lengths, out, 1, k, 1, aux_i, aux_l)
    return out


_CUTE_SELECTORS = {}


def cute_topk(scores: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The exact CuTe DSL radix-filter decode Top-K of FP32 `scores` [rows, width] over each row's leading `lengths`
    columns into `out` [rows, k] (unordered columns, -1 tail on short rows; the same set as `radix_topk`), one launch;
    the old SM120 stack's `small_decode_select` for its split-key batches. Rows are padded with -inf to the kernel's
    32-byte rows when needed."""
    from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation

    rows, k = out.shape
    width = scores.shape[1]
    selector = _CUTE_SELECTORS.get(k)
    if selector is None:  # a stateless launcher, one per k
        selector = _CUTE_SELECTORS[k] = TopK(
            k,
            prefill_implementation=TopKImplementation.CUDA_RADIX,
            decode_implementation=TopKImplementation.CUTE_DSL_RADIX,
            wide_fp32_rows=True,
            split_long_rows=True,
        )
    if scores.stride(1) != 1 or scores.stride(0) % 8 or scores.data_ptr() % 32 or width % 8:
        scores = torch.nn.functional.pad(scores.contiguous(), (0, -width % 8), value=-torch.inf)
    return selector(
        scores,
        out,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        next_n=1,
        max_seq_len=scores.shape[1],
    )


def _publish(scores, lengths, visible, first, want_cand, pub) -> None:
    """The candidate source's publication of rows `[first, first + live)` from their dense FP32 `scores` (the shared
    indexer's `_publish_block_candidates` with the CUDA radix block Top-K): block maxima over `block` positions (the
    newest visible block always in), the best `blocks` blocks, their positions."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
        candidate_block_max_,
        expand_candidates_,
    )

    block, nblocks = want_cand
    live, width = scores.shape
    dev = scores.device
    rows = slice(first, first + live)
    # dense columns are logical positions, every unbacked or invisible one -inf already: every page counts as valid,
    # rows start at 0, end at their visible width and span the decode width
    valid = torch.ones(-(-width // INDEX_PAGE_ROWS), dtype=torch.bool, device=dev)
    zeros = torch.zeros(live, dtype=torch.int32, device=dev)
    widths = torch.full((live,), width, dtype=torch.int32, device=dev)
    blocks = torch.empty(live, -(-width // block), dtype=torch.float32, device=dev)
    counts = torch.empty(live, dtype=torch.int32, device=dev)
    candidate_block_max_(
        scores,
        valid,
        0,
        visible,
        first,
        zeros,
        lengths,
        widths,
        blocks,
        counts,
        block,
        INDEX_PAGE_ROWS,
    )
    selected = torch.full((live, nblocks), -1, dtype=torch.int32, device=dev)
    torch.ops.trtllm.indexer_topk_prefill(blocks, zeros, counts, selected, nblocks)
    expand_candidates_(
        selected, blocks, visible, first, widths, pub[0][rows], block, pub[1][rows], pub[2][rows].view(-1),
        _SPARSE_BLOCK,
    )  # fmt: skip


def _empty_publication(n: int, want_cand, dev):
    cw = publication_width(want_cand)
    return (
        torch.full((n, cw), -1, dtype=torch.int32, device=dev),
        torch.zeros(n, cw // _SPARSE_BLOCK, dtype=torch.int32, device=dev),
        torch.zeros(n, 1, dtype=torch.int32, device=dev),
    )


def reference_row_scores(
    qf, w, visible, rid, index_pool, table, ratio, max_positions, t
) -> torch.Tensor:
    """fp32 `[length]` scores of step row `t` over its request's positions `[0, length)`, `length = min(visible,
    max_positions)`: `sum_h w[h] relu(q[h] . k)` of the dequantized query `qf [n, h, 128]` and keys, -inf where the
    position has no page. A test reference helper (plain PyTorch)."""
    length = max(0, min(int(visible[t]), max_positions))
    if length == 0:
        return torch.empty(0, dtype=torch.float32, device=qf.device)
    keys, mapped = _request_keys(index_pool, table, int(rid[t]), length, ratio)
    s = (torch.einsum("hd,kd->hk", qf[t], keys).relu() * w[t].float()[:, None]).sum(0)
    return s.masked_fill(~mapped, float("-inf"))


def reference_select(row: torch.Tensor, topk: int, cands=None, t: int = 0) -> torch.Tensor:
    """The picks of one row's dense scores `row [length]`: the best `topk` finite positions ascending; for a consumer
    (`cands`) the candidate positions' scores (-inf at or past `length`), all leading `counts` of them when at most
    `topk`, else the best `topk`, mapped to positions ascending."""
    length, dev = row.shape[0], row.device
    if cands is None:
        top = row.topk(min(topk, length))
        return top.indices[top.values > float("-inf")].sort().values
    cnt = int(cands[2][t].reshape(-1)[0])
    pos_c = cands[0][t].long()[:cnt]
    sc = torch.where(
        (pos_c >= 0) & (pos_c < length),
        row[pos_c.clamp(0, max(length - 1, 0))]
        if length
        else torch.full_like(pos_c, 0, dtype=torch.float32),
        torch.tensor(float("-inf"), device=dev),
    )
    chosen = sc.topk(min(topk, cnt)).indices if cnt > topk else torch.arange(cnt, device=dev)
    return pos_c[chosen].sort().values


class Csa2IndexerRowpar(OpWrapper):
    """This rank's rows of a generation step's top-`topk` compressed positions: `(local int32 [m, topk], publication
    or None)`, local row `i` the picks of step row `first + i` (ascending, -1 padded; rows past `live` all -1), with
    `(m, first, live) = row_split(n, tp, rank)`.

    `q` is the index query pair `csa2_store_rows` quantized (data int8 `[n, h, 64]`, scales uint8 `[n, h, 4]`), `w`
    `[n, h]` fp32 head weights (already scaled), `visible` int `[n]` each row's visible compressed positions, `rid`
    int `[n]` each row's request (its page-table row), `index_pool` the owner's INDEX pages (uint8, 64-row footer
    pages), `table` its GLOBAL page table (int32, `128 // ratio` positions a page), `max_positions` the pool's position
    bound (the static decode width). `want_cand = (block, blocks)` (the candidate source) also returns the publication
    `(positions [n, cw], block ids [n, cw / 8], counts [n, 1])` int32 with only this rank's rows written (the rest -1 /
    0); `cands` (a candidate consumer) is that publication of its source, whose rows `[first, first + live)` this rank
    reads. CUDA-graph safe: every shape is a host integer of `(n, tp, rank)` and the step's static widths."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c16 decode, ratio 2 (layers 2-19): 9 rows over 4 ranks (3, 3, 3, 0 live rows)",
            spec=dict(ratio=2, rows=9, tp=4),
        ),
        Cell(why="c64 decode, ratio 1: 64 rows over 4 ranks", spec=dict(ratio=1, rows=64, tp=4)),
        Cell(why="c128 decode, ratio 2: 128 rows over 4 ranks", spec=dict(ratio=2, rows=128, tp=4)),
        Cell(
            why="c32 decode, the candidate source (layer 20: 8-position blocks, 2048 blocks), row-sharded publication",
            spec=dict(ratio=1, rows=32, tp=4, source=True),
        ),
        Cell(
            why="c32 decode, the candidate consumer (layer 24) over its source's publication, row-sharded",
            spec=dict(ratio=1, rows=32, tp=4, consumer=True),
        ),
        Cell(
            why="c1 decode, the candidate source on one rank: every row scored and published (split-key batches)",
            spec=dict(ratio=1, rows=1, tp=1, source=True),
        ),
        Cell(
            why="c8 decode, the candidate source on one rank: every row scored and published (split-key batches)",
            spec=dict(ratio=1, rows=8, tp=1, source=True),
        ),
    )
    note = """
    The scores are the dense path's FP32 per-key computation (exact E2M1 x UE8M0 products, FP32 accumulation in the
    kernel's order), so picks agree with the dense fp32 reference up to near-ties at the k-th score; the unreachable
    (-1) picks and the candidate counts agree exactly. Allocates its outputs, the scores `[live, width]` and the radix
    Top-K's split-work scratch per call (the graph pool under capture); syncs nothing.
    """

    def __call__(
        self, q, w: torch.Tensor, visible: torch.Tensor, rid: torch.Tensor, index_pool: torch.Tensor,
        table: torch.Tensor, ratio: int, topk: int, max_positions: int, tp: int, rank: int,
        want_cand: Optional[Tuple[int, int]] = None, cands: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> tuple:  # fmt: skip
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import map_selection_

        data, scale = q
        n, dev = data.shape[0], data.device
        m, first, live = row_split(n, tp, rank)
        local = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
        pub = _empty_publication(n, want_cand, dev) if want_cand is not None else None
        if live == 0:
            return local, pub
        positions = cands[0] if cands is not None else None
        width = positions.shape[1] if cands is not None else max_positions
        lengths = torch.empty(live, dtype=torch.int32, device=dev)
        scores = paged_decode_scores(
            data, scale, w, index_pool.view(-1, INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES), table, rid, visible,
            128 // ratio, max_positions, width, first, live, positions=positions, lengths=lengths,
            limits=cands[2].view(-1) if cands is not None else None,
        )  # fmt: skip
        if want_cand is not None:
            _publish(scores, lengths, visible, first, want_cand, pub)
        picks = radix_topk(scores, lengths, local[:live])
        if cands is None:
            finalize_dense(picks, scores, picks)
        else:
            rows = slice(first, first + live)
            map_selection_(picks, cands[0][rows], cands[2][rows].reshape(-1))
        return local, pub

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
        want_cand=None,
        cands=None,
    ) -> tuple:
        """Dense fp32 scores of each of this rank's rows over its request's positions below `min(visible,
        max_positions)` (unmapped pages -inf), then the picks of `reference_select`; the candidate source's
        publication of the same rows as csa2_indexer_sm120's reference publishes it."""
        qf = _dequant_queries(q)
        n, dev = qf.shape[0], qf.device
        m, first, live = row_split(n, tp, rank)
        local = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
        pub = _empty_publication(n, want_cand, dev) if want_cand is not None else None
        for i in range(live):
            t = first + i
            row = reference_row_scores(
                qf, w, visible, rid, index_pool, table, ratio, max_positions, t
            )
            if want_cand is not None:
                _ref_candidates(row, row.shape[0], want_cand, [x[t] for x in pub])
            pick = reference_select(row, topk, cands, t)
            local[i, : pick.numel()] = pick.int()
        return local, pub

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
        want_cand=None,
        cands=None,
    ) -> None:
        data, scale = q
        assert (
            data.dtype in (torch.int8, torch.uint8) and data.dim() == 3 and data.shape[2] == 64
        ), "packed index queries: int8 [n, h, 64] E2M1 data"
        n, heads = data.shape[:2]
        assert (
            data.is_contiguous() and scale.numel() == n * heads * 4 and scale.dtype == torch.uint8
        ), "contiguous codes and four UE8M0 scale bytes per head"
        assert (
            1 <= heads <= 64
            and w.shape == (n, heads)
            and w.dtype == torch.float32
            and w.stride(1) == 1
        )
        for t in (visible, rid):
            assert t.shape == (n,) and t.dtype in (torch.int32, torch.int64) and t.stride(0) == 1
        assert ratio in (1, 2), (
            "a GLOBAL page is 128 // ratio positions in whole 64-row index pages"
        )
        assert (
            index_pool.dtype == torch.uint8
            and index_pool.numel() % (INDEX_PAGE_ROWS * INDEX_ROW_BYTES) == 0
        )
        assert paged_operands_aligned(
            data, index_pool.view(-1, INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES)
        ), "the kernel loads 4-byte words of the codes and the pages"
        assert table.dim() == 2 and table.dtype in (torch.int32, torch.int64)
        assert table.shape[1] <= 1 or table.stride(1) == 1, "page-table rows contiguous"
        assert 1 <= tp and 0 <= rank < tp and n >= 1
        assert 0 < topk <= 2048 and max_positions > topk, (
            "a row wider than top-k (narrower layers keep the dense path)"
        )
        assert want_cand is None or cands is None, (
            "the candidate source publishes, a consumer reads"
        )
        if cands is not None:
            pos_c, _, counts = cands
            assert (
                pos_c.dtype == torch.int32
                and pos_c.dim() == 2
                and pos_c.shape[0] == n
                and pos_c.stride(1) == 1
            )
            assert topk <= pos_c.shape[1] <= 65536, "the mapped selection reads at most 64K columns"
            assert counts.dtype == torch.int32 and counts.numel() == n and counts.is_contiguous()


csa2_indexer_rowpar = Csa2IndexerRowpar()
