# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 candidate consumers on SM120: dense scores of the shared prefix, then the candidates.

A candidate consumer (a Reindex layer with a candidate source, layer 24 of the 1017
checkpoint) selects its keys among the candidate positions its source (layer 20)
published. The shared ``CSA2Indexer`` scores only those candidates with DeepGEMM's
sparse MQA logits, which are SM100-family only. This indexer scores a consumer's rows
the way its source's rows are scored on SM120: each prepared packed group gathers the
rows' compressed prefixes of the shared key cache and runs the dense FP4 MQA logits.
It then reads each row's candidate columns and selects among them with the shared
mapped selection, so the selected positions follow the shared consumer contract.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import mask_packed_logits_
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    CSA2IndexerGroup,
    CSA2TrtllmMetadata,
)
from tensorrt_llm._torch.distributed.ops import allgather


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


class CandidateConsumerIndexer(CSA2Indexer):
    """``CSA2Indexer`` whose candidate consumers use the dense SM120 MQA logits."""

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
        if not layer.consumes_candidates:
            return super().sparse_attn_indexer(
                metadata, hidden_states, q_fp8, k_fp8, k_scale, weights, q_scale, is_generation
            )
        if is_generation is not None:
            raise ValueError("CSA2 prediction requires the complete model query batch")
        count = hidden_states.shape[0]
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
