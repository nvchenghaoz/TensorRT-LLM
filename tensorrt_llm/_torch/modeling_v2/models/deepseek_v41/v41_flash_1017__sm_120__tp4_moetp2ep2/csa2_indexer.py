# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's CSA2 indexer on SM120: row-parallel and split-key decode, and dense candidate
consumers.

Row-parallel decode. On SM120 the shared indexer scores decode rows as packed groups (there is no
native paged decode scoring): each rank gathers every decode row's compressed prefix at the full
decode width and runs the dense FP4 MQA logits over all of them, although the index queries,
head weights and keys are replicated on every attention-TP rank. For generation-only batches of
``ROWPAR_MIN_ROWS..ROWPAR_MAX_ROWS`` rows with attention TP > 1, this indexer instead splits the
rows across the TP group (``ops/indexer/rowpar.py``): each rank scores its rows straight from the
paged index keys (``ops/indexer/scores.py``, FP32 scores as the dense path computes them), selects
them with the shared exact decode Top-K and finalize, and the ranks all-gather the int32
selections. Every indexer layer of the forward takes the same route (the gate depends on the batch
geometry and the process only). The candidate source publishes candidates for its own rows only;
its consumers, on the same rank and with the same split, read only those rows.

Split-key decode. Generation-only batches of ``SPLITKEY_MIN_ROWS..SPLITKEY_MAX_ROWS`` rows with
attention TP > 1 are too few rows to split: each rank instead scores every row over 1/tp of its keys
(``ops/indexer/splitkey.py``: the key range dealt to the ranks in 64-column tiles, so any visible
prefix splits evenly), selects each row's exact top-k among its keys, and the ranks all-gather the
selected positions with their FP32 scores; every rank then selects the exact top-k of the ``tp *
top_k`` candidates of each row (the shared decode Top-K and the shared mapped finalize). The
candidate source cannot split (its publication needs every key's score on every rank): at these
batches every rank scores all of its rows' keys with the paged scorer (``rowpar_decode`` with one
rank, a single launch over every key tile instead of one under-occupied DeepGEMM call per packed
group) and publishes full candidate rows; a consumer splits its candidate columns like any layer.
Every selection of these batches (per rank, merge, and the source's) runs the exact CuTe DSL
radix-filter decode Top-K where CuTe DSL is available (``small_decode_select``), else the exact
CUDA radix decode Top-K.

Candidate consumers otherwise (a Reindex layer with a candidate source, layer 24 of the 1017
checkpoint, selects its keys among the candidate positions its source, layer 20, published). The
shared ``CSA2Indexer`` scores only those candidates with DeepGEMM's sparse MQA logits, which are
SM100-family only. This indexer scores a consumer's rows the way its source's rows are scored on
SM120: each prepared packed group gathers the rows' compressed prefixes of the shared key cache and
runs the dense FP4 MQA logits. It then reads each row's candidate columns and selects among them
with the shared mapped selection, so the selected positions follow the shared consumer contract.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
    finalize_selection_,
    mask_packed_logits_,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    CSA2IndexerGroup,
    CSA2TrtllmMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import INDEX_PAGE_ROWS
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed.ops import allgather
from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation

from .ops.indexer import rowpar as _rowpar
from .ops.indexer import scores as _rowpar_scores
from .ops.indexer import splitkey as _splitkey


def candidate_logits(
    logits: torch.Tensor, candidates: torch.Tensor, row_lengths: torch.Tensor
) -> torch.Tensor:
    """FP32 ``[rows, candidate_width]`` scores of each row's candidate positions.

    ``logits`` are a packed group's dense scores, whose column ``j`` of a row is its
    logical position ``j`` (masked to -inf where the key is invalid). Candidate
    entries that are -1 or at or past the row's visible length score -inf.
    """
    safe = candidates.long().clamp(0, max(logits.shape[1] - 1, 0))
    scores = logits.float().gather(1, safe)
    usable = (candidates >= 0) & (candidates.long() < row_lengths.long()[:, None])
    return scores.masked_fill(~usable, -torch.inf).contiguous()


# Decode batches the row-parallel route serves (the c16 .. c128 decode graphs), the recipe's row-split
# range. Smaller and larger batches keep the dense path.
ROWPAR_MIN_ROWS = 9
ROWPAR_MAX_ROWS = 128
# Decode batches the split-key route serves (the c1 .. c8 decode graphs): every batch below the row split.
SPLITKEY_MIN_ROWS = 1
SPLITKEY_MAX_ROWS = ROWPAR_MIN_ROWS - 1

# metadata attribute: {candidate source layer: its row-sharded publication tensor of this forward}
_ROW_SHARDED = "_dsv41_rowpar_sharded_candidates"

# (device, kind, size) -> (constant tensor, created while capturing)
_RETAINED: dict = {}


def _retained(
    device: torch.device,
    kind: str,
    size: int,
    dtype: torch.dtype,
    fill: Callable[[torch.Tensor], None],
) -> torch.Tensor:
    """A constant ``[size]`` tensor kept for the process lifetime, so captured graphs keep reading it.

    One created during a capture lives in the graphs' memory pool, where other graphs' temporaries
    can reuse its blocks, so it is refilled on every call (captured fills refill it on every replay);
    one created eagerly is filled once.
    """
    key = (str(device), kind, int(size))
    entry = _RETAINED.get(key)
    if entry is None:
        tensor = torch.empty((size,), dtype=dtype, device=device)
        fill(tensor)
        entry = _RETAINED[key] = (tensor, torch.cuda.is_current_stream_capturing())
    elif entry[1]:
        fill(entry[0])
    return entry[0]


def _dense_positions(device: torch.device, width: int) -> torch.Tensor:
    """int32 ``[width]``: logical position ``j`` of dense column ``j``."""
    return _retained(device, "positions", width, torch.int32, lambda t: torch.arange(width, out=t))


def _all_valid(device: torch.device, pages: int) -> torch.Tensor:
    """bool ``[pages]`` of ``True`` (rounded up to whole words): every page valid."""
    return _retained(device, "valid", -(-pages // 4) * 4, torch.bool, lambda t: t.fill_(True))


def _filled_rows(device: torch.device, rows: int, value: int) -> torch.Tensor:
    return _retained(device, f"rows={value}", rows, torch.int32, lambda t: t.fill_(value))


def row_sharded(metadata: CSA2TrtllmMetadata, source: int, candidates: torch.Tensor) -> bool:
    """Whether ``candidates`` is ``source``'s row-sharded publication of this forward (each rank
    published only its own decode rows)."""
    return metadata.__dict__.get(_ROW_SHARDED, {}).get(source) is candidates


class Sm120Indexer(CSA2Indexer):
    """``CSA2Indexer`` with the row-parallel and split-key SM120 decode and dense SM120 candidate
    consumers."""

    def sparse_attn_indexer(
        self,
        metadata: CSA2TrtllmMetadata,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k_fp8: torch.Tensor | None,
        k_scale: torch.Tensor | None,
        weights: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        is_generation: bool | None = None,
    ) -> torch.Tensor:
        layer = self.layout.layer(self.layer_idx)
        count = hidden_states.shape[0]
        source_candidates = (
            metadata.csa2_candidates.get(layer.candidate_source)
            if layer.consumes_candidates
            else None
        )
        route = None
        if is_generation is None:
            route = self._rowpar_route(metadata, count, q_fp8, q_scale, weights, source_candidates)
        if route is not None:
            return self._rowpar_indexer(
                metadata, count, q_fp8, q_scale, weights, source_candidates, *route
            )
        if is_generation is None:
            route = self._splitkey_route(
                metadata, count, q_fp8, q_scale, weights, source_candidates
            )
        if route is not None:
            return self._splitkey_indexer(
                metadata, count, q_fp8, q_scale, weights, source_candidates, *route
            )
        if is_generation is None and self._small_source_route(
            metadata, count, q_fp8, q_scale, weights
        ):
            return self._rowpar_indexer(
                metadata, count, q_fp8, q_scale, weights, None, 1, 0, sharded=False, small=True
            )
        if source_candidates is not None and row_sharded(
            metadata, layer.candidate_source, source_candidates
        ):
            raise RuntimeError(
                "CSA2 candidate source published row-sharded candidates, but this consumer "
                "cannot take the row-parallel decode"
            )
        if not layer.consumes_candidates:
            return super().sparse_attn_indexer(
                metadata, hidden_states, q_fp8, k_fp8, k_scale, weights, q_scale, is_generation
            )
        if is_generation is not None:
            raise ValueError("CSA2 prediction requires the complete model query batch")
        visible = metadata.csa2_visible_lengths[self.layer_idx]
        device = q_fp8.device
        logical = torch.empty((count, self.index_topk), dtype=torch.int32, device=device)
        metadata.csa2_indices[self.layer_idx] = logical
        prior = None
        if self.top_k.needs_gvr_prior:
            metadata.register_indexer_reset(
                self.layer_idx, lambda: self.top_k.reset_gvr_emission_rows(slice(None))
            )
            prior = metadata.prepare_indexer_prior(self.layer_idx, self.index_topk)
        candidates = metadata.csa2_candidates.get(layer.candidate_source)
        counts = metadata.csa2_candidate_counts.get(layer.candidate_source)
        if candidates is None or candidates.ndim != 2 or candidates.shape[0] != count:
            raise ValueError("CSA2 candidate source must publish matching full-query rows first")
        if counts is None:
            raise ValueError("CSA2 candidate source published no candidate counts")
        metadata.wait_candidates(layer.candidate_source)
        counts = counts.reshape(-1)

        max_positions = metadata.csa2_global_max_positions[layer.kv_source]
        graph_mode = metadata.is_cuda_graph or torch.cuda.is_current_stream_capturing()
        ranges = metadata.csa2_request_query_ranges
        short_bound = (
            max_positions
            if graph_mode
            else min(
                max_positions,
                max(
                    (prefix + end - begin) // layer.compress_ratio
                    for prefix, (begin, end) in zip(metadata.csa2_request_start_positions, ranges)
                )
                if ranges
                else 0,
            )
        )
        if self.options.skip_indexer_for_short_seqs and short_bound <= self.index_topk:
            slots = metadata.global_slot_tile(self.layer_idx, 0, count, candidates)
            self._select_all_visible(torch.where(slots >= 0, candidates, -1), visible, logical)
        else:
            self._join_index_ready()
            num_contexts = metadata.csa2_num_context_requests
            decode_start = ranges[num_contexts][0] if num_contexts < len(ranges) else count
            if decode_start < count and not metadata.csa2_indexer_decode_planned:
                raise ValueError("CSA2 metadata planned no packed groups for these decode rows")
            radix = None
            if decode_start < count:
                radix_indices = torch.empty(
                    (count, 10, self.index_topk), dtype=torch.int32, device=device
                )
                radix = (radix_indices, torch.empty_like(radix_indices, dtype=torch.float32))
            for group in metadata.csa2_indexer_groups[layer.kv_source]:
                self._run_candidate_group(
                    metadata,
                    layer.kv_source,
                    group,
                    q_fp8,
                    weights,
                    q_scale,
                    visible,
                    candidates,
                    counts,
                    logical,
                    radix,
                )
        if prior is not None:
            metadata.publish_indexer_prior(self.layer_idx, logical)
        return logical

    def _rowpar_route(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        weights: torch.Tensor,
        candidates: Optional[torch.Tensor],
    ) -> Optional[tuple[int, int]]:
        """``(tp, rank)`` when this forward's rows take the row-parallel decode, else None.

        Generation-only batches of ``ROWPAR_MIN_ROWS..ROWPAR_MAX_ROWS`` rows, see ``_paged_route``.
        """
        if not ROWPAR_MIN_ROWS <= count <= ROWPAR_MAX_ROWS:
            return None
        return self._paged_route(metadata, count, q_data, q_scale, weights, candidates)

    def _splitkey_route(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        weights: torch.Tensor,
        candidates: Optional[torch.Tensor],
    ) -> Optional[tuple[int, int]]:
        """``(tp, rank)`` when this layer's rows take the split-key decode, else None.

        Generation-only batches of ``SPLITKEY_MIN_ROWS..SPLITKEY_MAX_ROWS`` rows (``_paged_route``)
        on every layer but the candidate source, whose rank's share of the split columns holds at
        least ``index_topk`` columns. Host values only: every rank takes the same route.
        """
        if not SPLITKEY_MIN_ROWS <= count <= SPLITKEY_MAX_ROWS:
            return None
        layer = self.layout.layer(self.layer_idx)
        if layer.candidate_source == self.layer_idx:
            return None
        route = self._paged_route(metadata, count, q_data, q_scale, weights, candidates)
        if route is None:
            return None
        width = (
            candidates.shape[1]
            if layer.consumes_candidates
            else metadata.csa2_global_max_positions[layer.kv_source]
        )
        if _rowpar_scores.split_width(int(width), route[0]) < self.index_topk:
            return None
        if layer.consumes_candidates and not metadata.csa2_candidate_counts[
            layer.candidate_source
        ].is_contiguous():
            return None
        return route

    def _small_source_route(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        weights: torch.Tensor,
    ) -> bool:
        """Whether the candidate source scores this forward's rows itself on every rank (one-rank
        ``rowpar_decode``, full publication): the split-key batches, gated as ``_paged_route``."""
        if not SPLITKEY_MIN_ROWS <= count <= SPLITKEY_MAX_ROWS:
            return False
        layer = self.layout.layer(self.layer_idx)
        if layer.candidate_source != self.layer_idx or layer.consumes_candidates:
            return False
        return self._paged_route(metadata, count, q_data, q_scale, weights, None) is not None

    def _paged_route(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        weights: torch.Tensor,
        candidates: Optional[torch.Tensor],
    ) -> Optional[tuple[int, int]]:
        """``(tp, rank)`` when this forward's ``count`` rows can take a paged TP-parallel decode.

        Generation-only batches with attention TP > 1 (no attention DP) on SM120, with the exact
        radix decode Top-K and no GVR prior, and operands the paged scorer serves. Every input is a
        host value of the batch geometry or the process, identical on every rank and every indexer
        layer of the forward.
        """
        mapping = getattr(metadata, "mapping", None)
        if mapping is None or mapping.enable_attention_dp or mapping.tp_size <= 1:
            return None
        if metadata.csa2_num_context_requests != 0 or q_scale is None or not q_data.is_cuda:
            return None
        if torch.cuda.get_device_capability(q_data.device)[0] != 12:
            return None
        if (
            self.top_k.needs_gvr_prior
            or self.top_k.decode_implementation != TopKImplementation.CUDA_RADIX
        ):
            return None
        layer = self.layout.layer(self.layer_idx)
        source = layer.kv_source
        max_positions = metadata.csa2_global_max_positions[source]
        if max_positions <= self.index_topk:
            return None
        width = max_positions
        if layer.consumes_candidates:
            counts = metadata.csa2_candidate_counts.get(layer.candidate_source)
            if (
                candidates is None
                or candidates.dtype != torch.int32
                or candidates.dim() != 2
                or candidates.shape[0] != count
                or candidates.shape[1] < self.index_topk
                or counts is None
                or counts.numel() != count
                or counts.dtype != torch.int32
            ):
                return None
            width = candidates.shape[1]
        if not _rowpar_scores.paged_decode_supported(
            q_data,
            q_scale,
            weights,
            metadata.kv_cache_manager.get_index_pages(source),
            metadata.csa2_global_page_tables[source],
            metadata.csa2_token_requests,
            metadata.csa2_visible_lengths[self.layer_idx],
            width,
            count,
            candidates if layer.consumes_candidates else None,
        ):
            return None
        return int(mapping.tp_size), int(mapping.tp_rank)

    def _rowpar_publication(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        max_positions: int,
        visible: torch.Tensor,
        sharded: bool = True,
    ) -> Callable[[torch.Tensor, int, Optional[torch.Tensor]], None]:
        """The candidate source's publication buffers (as the shared indexer allocates them), and
        the hook that publishes one rank's rows from its FP32 scores.

        Only this rank's rows are published (the rest keep -1 candidates and zero counts) and, with
        ``sharded``, the publication is marked row-sharded: its consumers take the row-parallel
        decode too and read only the rows this rank owns. Without it the rank publishes every row.
        """
        device = visible.device
        self._configure_candidate_topk(max_positions)
        block_size = self.layout.candidate_block_size
        width = min(self.layout.candidate_topk_blocks, -(-max_positions // block_size)) * block_size
        if self.sparse_block:
            align = 4 * self.sparse_block
            width = -(-width // align) * align
        published = torch.full((count, width), -1, dtype=torch.int32, device=device)
        metadata.csa2_candidates[self.layer_idx] = published
        blocks = counts = None
        if self.sparse_block:
            blocks = torch.zeros(
                (count, width // self.sparse_block), dtype=torch.int32, device=device
            )
            counts = torch.zeros((count, 1), dtype=torch.int32, device=device)
            metadata.csa2_candidate_blocks[self.layer_idx] = blocks
            metadata.csa2_candidate_counts[self.layer_idx] = counts
        if sharded:
            metadata.__dict__.setdefault(_ROW_SHARDED, {})[self.layer_idx] = published

        def publish(scores: torch.Tensor, first: int, lengths: Optional[torch.Tensor]) -> None:
            # Dense columns are logical positions and every unbacked or invisible one is -inf
            # already: all pages count as valid, rows start at 0, end at their visible width and
            # span the decode width (the packed decode group's row bounds).
            live, columns = scores.shape
            rows = slice(first, first + live)
            self._publish_block_candidates(
                scores,
                _all_valid(device, -(-columns // INDEX_PAGE_ROWS)),
                0,
                visible,
                first,
                _filled_rows(device, live, 0),
                lengths,
                _filled_rows(device, live, columns),
                published[rows],
                blocks[rows] if blocks is not None else None,
                counts.view(-1)[rows] if counts is not None else None,
                INDEX_PAGE_ROWS,
            )

        return publish

    def _radix_scratch(self, rows: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The native radix decode Top-K's split-work buffers for ``rows`` rows."""
        indices = torch.empty((rows, 10, self.index_topk), dtype=torch.int32, device=device)
        return indices, torch.empty_like(indices, dtype=torch.float32)

    def _small_decode_top_k(self) -> Optional[TopK]:
        """The exact CuTe DSL radix-filter decode Top-K of the split-key batches, or None."""
        if not IS_CUTLASS_DSL_AVAILABLE:
            return None
        selector = self.__dict__.get("_small_top_k")
        if selector is None:
            selector = TopK(
                self.index_topk,
                prefill_implementation=self._exact_top_k,
                decode_implementation=TopKImplementation.CUTE_DSL_RADIX,
                wide_fp32_rows=True,
                split_long_rows=True,
            )
            # A plain attribute: the selector holds no state worth registering.
            self.__dict__["_small_top_k"] = selector
        return selector

    def small_decode_select(
        self, scores: torch.Tensor, out: torch.Tensor, lengths: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Exact top-k columns of FP32 ``scores`` [rows, width] over each row's leading ``lengths``
        columns (all when None) -> ``out`` [rows, top_k], unordered: the CuTe DSL radix-filter
        decode Top-K (one launch per call, padded to its 32-byte rows when needed), or without
        CuTe DSL the shared CUDA radix decode Top-K."""
        rows, width = scores.shape
        selector = self._small_decode_top_k()
        if selector is None or rows == 0 or width == 0:
            aux = self._radix_scratch(rows, scores.device)
            return self.select_prepared_scores(
                scores,
                out,
                None,
                lengths,
                is_prefill=False,
                radix_aux_indices=aux[0],
                radix_aux_logits=aux[1],
            )
        if lengths is None:
            lengths = self._constant_rows(rows, width, scores.device)
        if (
            scores.stride(1) != 1
            or scores.stride(0) % 8
            or scores.data_ptr() % 32
            or scores.shape[1] % 8
        ):
            scores = F.pad(scores.contiguous(), (0, -width % 8), value=-torch.inf)
        return selector(
            scores,
            out,
            is_prefill=False,
            sequence_lengths=lengths,
            scan_lengths=lengths,
            next_n=1,
            max_seq_len=scores.shape[1],
        )

    def rowpar_dense_select(
        self,
        scores: torch.Tensor,
        out: torch.Tensor,
        lengths: torch.Tensor,
        small: bool = False,
    ) -> torch.Tensor:
        """Exact top-k of dense FP32 ``scores`` [rows, width] (column = logical position, -inf where
        not selectable) over each row's leading ``lengths`` columns -> ``out`` [rows, top_k]: the
        shared exact decode Top-K (``small``: ``small_decode_select``), then the shared finalize
        (ascending positions of the finite selections, -1 padding), as the packed decode groups
        select."""
        rows, width = scores.shape
        if small:
            self.small_decode_select(scores, out, lengths)
        else:
            aux = self._radix_scratch(rows, scores.device)
            self.select_prepared_scores(
                scores,
                out,
                None,
                lengths,
                is_prefill=False,
                radix_aux_indices=aux[0],
                radix_aux_logits=aux[1],
            )
        return finalize_selection_(
            out,
            width,
            scores=scores,
            positions=_dense_positions(scores.device, width).expand(rows, width),
        )

    def rowpar_candidate_select(
        self,
        scores: torch.Tensor,
        out: torch.Tensor,
        candidates: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Exact top-k of candidate-ordered FP32 ``scores`` [rows, cw] -> ``out``: the shared
        consumer selection over each row's leading ``counts`` columns, mapped to ``candidates``.

        As in the shared contract, every selected column below ``counts`` is emitted, finite or not.
        The source publishes only visible, backed positions there, so they all score finite; were
        some -inf, which of them fill a short row would follow the radix Top-K's launch (it depends
        on the row count), and the row split would no longer reproduce one rank's selection."""
        aux = self._radix_scratch(out.shape[0], scores.device)
        return self._select_mapped_logits(
            scores,
            candidates,
            out,
            counts,
            is_prefill=False,
            radix_aux_indices=aux[0],
            radix_aux_logits=aux[1],
        )

    def _rowpar_indexer(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        candidates: Optional[torch.Tensor],
        tp: int,
        rank: int,
        sharded: bool = True,
        small: bool = False,
    ) -> torch.Tensor:
        """Row-parallel decode of every row (``ops/indexer/rowpar.py``) -> ``[count, index_topk]``.

        ``sharded``: a candidate source's publication is row-sharded (False with one rank: it
        publishes every row). ``small``: dense rows select with ``small_decode_select``."""
        layer = self.layout.layer(self.layer_idx)
        source = layer.kv_source
        visible = metadata.csa2_visible_lengths[self.layer_idx]
        max_positions = metadata.csa2_global_max_positions[source]
        top_k = self.index_topk
        # Everything below may read the side stream's index weights.
        self._join_index_ready()

        publish = None
        if layer.candidate_source == self.layer_idx:
            publish = self._rowpar_publication(metadata, count, max_positions, visible, sharded)
        if candidates is not None:
            counts = metadata.csa2_candidate_counts[layer.candidate_source].reshape(-1)
            metadata.wait_candidates(layer.candidate_source)

            def select(scores, out, first, lengths) -> None:
                rows = slice(first, first + out.shape[0])
                self.rowpar_candidate_select(scores, out, candidates[rows], counts[rows])

        else:

            def select(scores, out, first, lengths) -> None:
                self.rowpar_dense_select(scores, out, lengths, small)

        logical = _rowpar.rowpar_decode(
            q_data,
            q_scale,
            weights,
            pages=metadata.kv_cache_manager.get_index_pages(source),
            table=metadata.csa2_global_page_tables[source],
            requests=metadata.csa2_token_requests,
            visible=visible,
            page_size=metadata.csa2_global_page_sizes[source],
            max_positions=max_positions,
            top_k=top_k,
            row_start=0,
            row_end=count,
            tp=tp,
            rank=rank,
            select=select,
            gather=lambda local: _rowpar.gather_rows(local, count, metadata.mapping),
            candidates=candidates,
            publish=publish,
        )
        metadata.csa2_indices[self.layer_idx] = logical
        return logical

    def splitkey_local_select(
        self, scores: torch.Tensor, out: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Exact top-k columns of FP32 ``scores`` [rows, width] over each row's leading ``lengths``
        columns -> ``out`` [rows, top_k] (unordered; the pack drops -1 and ``-inf`` entries):
        ``small_decode_select``."""
        return self.small_decode_select(scores, out, lengths)

    def splitkey_merge(
        self, scores: torch.Tensor, positions: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """Exact top-k of the gathered candidates' FP32 ``scores`` [rows, tp * top_k] mapped to their
        ``positions`` -> ``out`` [rows, top_k]: ``small_decode_select``, then the shared mapped
        finalize (ascending positions of the finite selections, -1 padding)."""
        self.small_decode_select(scores, out, None)
        return finalize_selection_(out, scores.shape[1], scores=scores, positions=positions)

    def _splitkey_indexer(
        self,
        metadata: CSA2TrtllmMetadata,
        count: int,
        q_data: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        candidates: Optional[torch.Tensor],
        tp: int,
        rank: int,
    ) -> torch.Tensor:
        """Split-key decode of every row (``ops/indexer/splitkey.py``) -> ``[count, index_topk]``."""
        layer = self.layout.layer(self.layer_idx)
        source = layer.kv_source
        # Everything below may read the side stream's index weights.
        self._join_index_ready()
        counts = None
        if candidates is not None:
            counts = metadata.csa2_candidate_counts[layer.candidate_source].reshape(-1)
            metadata.wait_candidates(layer.candidate_source)
        logical = _splitkey.splitkey_decode(
            q_data,
            q_scale,
            weights,
            pages=metadata.kv_cache_manager.get_index_pages(source),
            table=metadata.csa2_global_page_tables[source],
            requests=metadata.csa2_token_requests,
            visible=metadata.csa2_visible_lengths[self.layer_idx],
            page_size=metadata.csa2_global_page_sizes[source],
            max_positions=metadata.csa2_global_max_positions[source],
            top_k=self.index_topk,
            row_start=0,
            row_end=count,
            tp=tp,
            rank=rank,
            select=self.splitkey_local_select,
            merge=self.splitkey_merge,
            gather=lambda packed: _rowpar.gather_rows(
                packed, count, metadata.mapping, band=(SPLITKEY_MIN_ROWS, SPLITKEY_MAX_ROWS)
            ),
            candidates=candidates,
            counts=counts,
        )
        metadata.csa2_indices[self.layer_idx] = logical
        return logical

    def _run_candidate_group(
        self,
        metadata: CSA2TrtllmMetadata,
        kv_source: int,
        group: CSA2IndexerGroup,
        q_data: torch.Tensor,
        weights: torch.Tensor,
        q_scale: torch.Tensor,
        visible: torch.Tensor,
        candidates: torch.Tensor,
        counts: torch.Tensor,
        output: torch.Tensor,
        radix: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Score a prepared group's rows densely and select among their candidates.

        The group plan is the candidate source's (both layers read ``kv_source``'s
        keys), so row bounds, TP query splitting and the gathered prefixes match the
        source's own scoring of these rows.
        """
        first, last, lo, hi = group.first, group.last, group.lo, group.hi
        if group.width <= 0 and group.sizes is None:
            output[first:last].fill_(-1)
            return
        if group.keys > 0:
            keys, scales, valid, rows = self._gather_prefix(
                metadata, kv_source, group.descriptors, group.keys, hi - lo, visible
            )
            row_starts, row_ends, row_lengths, _, _ = rows.unbind(0)
            logits = self._call_mqa_logits(
                q_data[lo:hi],
                keys,
                scales,
                weights[lo:hi],
                row_starts,
                row_ends,
                q_scale[lo:hi],
                clean_logits=False,
                max_seqlen_k=-(-group.width // 8) * 8,
            )
            mask_packed_logits_(logits, valid, row_starts, row_lengths)
            self._select_mapped_logits(
                candidate_logits(logits, candidates[lo:hi], row_lengths),
                candidates[lo:hi],
                output[lo:hi],
                counts[lo:hi],
                is_prefill=group.is_prefill,
                radix_aux_indices=radix[0][lo:hi] if radix is not None else None,
                radix_aux_logits=radix[1][lo:hi] if radix is not None else None,
            )
        elif hi > lo:
            output[lo:hi].fill_(-1)
        if group.sizes is not None:
            output[first:last] = allgather(
                output[lo:hi], metadata.mapping, dim=0, sizes=group.sizes
            )
