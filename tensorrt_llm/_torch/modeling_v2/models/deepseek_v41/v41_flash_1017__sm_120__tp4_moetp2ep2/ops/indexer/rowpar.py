# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-parallel CSA2 decode indexer: each TP rank scores and selects its share of the decode rows.

Ported from the cz-inference-engine DeepSeek-V4.1 recipe (``indexer_decode`` / ``_rowpar_decode_rows``
/ ``indexer_rowpar``). The index queries and head weights are replicated on every attention-TP
rank, and every rank reads the same paged index keys, so the decode rows split freely: with
``b`` decode rows and ``m = ceil(b / tp)``, rank ``r`` scores rows ``[r*m, r*m + m)`` clipped to
``b`` (its ``live`` rows), selects their top-k and the ranks all-gather the int32 ``[m, top_k]``
selections in rank order. Every rank keeps rows ``[:b]`` of the ``[tp*m, top_k]`` result, so all
ranks hold the identical ``[b, top_k]``. The rows past ``b`` (on the last ranks) are neither scored
nor selected; their gathered contents are dropped.

Every shape here is a host integer of (b, tp, rank): a CUDA graph captured at a padded decode batch
replays with exactly the shapes it captured, and the all-gather is always equal-sized.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from . import scores as _scores


def row_split(b: int, tp: int, rank: int) -> tuple[int, int, int]:
    """``(m, first, live)``: rows per rank, this rank's first row and how many of its rows are below ``b``."""
    if b < 0 or tp < 1 or not 0 <= rank < tp:
        raise ValueError(f"row_split: b={b}, tp={tp}, rank={rank}")
    m = -(-b // tp)
    first = rank * m
    return m, first, max(0, min(m, b - first))


def gather_rows(
    local: torch.Tensor, batch: int, mapping, band: Optional[tuple[int, int]] = None
) -> torch.Tensor:
    """All-gather ``local`` [m, k] over the TP group in rank order -> [tp * m, k].

    The ModelCore's IPC byte all-gather (``ops/comm/ipc.py``) serves it inside the decode graphs; it
    answers ``None`` outside its batch band (``band``, default its own), its stream or its setup, and
    then TensorRT-LLM's NCCL all-gather (equal sizes) runs. The route depends on shapes and
    process-wide state only, so every rank takes the same one.
    """
    from ..comm.ipc import ipc_all_gather_rows

    full = ipc_all_gather_rows(local, batch, **({"band": band} if band is not None else {}))
    if full is None:
        from tensorrt_llm._torch.distributed.ops import allgather

        full = allgather(local, mapping, dim=0)
    return full


def rowpar_decode(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    *,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    page_size: int,
    max_positions: int,
    top_k: int,
    row_start: int,
    row_end: int,
    tp: int,
    rank: int,
    select: Callable[[torch.Tensor, torch.Tensor, int, Optional[torch.Tensor]], None],
    gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    candidates: Optional[torch.Tensor] = None,
    publish: Optional[Callable[[torch.Tensor, int, Optional[torch.Tensor]], None]] = None,
    scorer: Callable[..., Optional[torch.Tensor]] = _scores.paged_decode_scores,
) -> torch.Tensor:
    """Top-k of decode rows ``[row_start, row_end)`` -> int32 ``[b, top_k]``, identical on every rank.

    Inputs are the complete model batch as ``CSA2Indexer.sparse_attn_indexer`` holds them (see
    ``scores.paged_decode_scores``). ``candidates`` (int32 [count, cw], ascending, -1 tail): score the
    published candidate positions (candidate consumers); otherwise logical positions
    ``[0, max_positions)``.

    ``select(scores, out, first, lengths)`` writes the exact top-k of this rank's FP32 ``scores``
    [live, width] (batch rows ``[first, first + live)``) into ``out`` [live, top_k] with the CSA2
    output contract; ``lengths`` is the rows' visible width for dense columns, ``None`` for candidates.
    ``publish(scores, first, lengths)``: the candidate source's publication of this rank's rows,
    before the selection. ``gather(local [m, top_k]) -> [tp * m, top_k]``: the rank-order all-gather
    (required when ``tp > 1``). ``scorer``: ``scores.paged_decode_scores`` or its reference.
    """
    b = row_end - row_start
    if b <= 0:
        raise ValueError("rowpar_decode needs at least one decode row")
    m, first, live = row_split(b, tp, rank)
    first += row_start
    width = int(candidates.shape[1]) if candidates is not None else int(max_positions)
    local = torch.empty((m, top_k), dtype=torch.int32, device=q_data.device)
    if live > 0:
        lengths = None
        if candidates is None:
            lengths = torch.empty((live,), dtype=torch.int32, device=q_data.device)
        scores = scorer(
            q_data,
            q_scale,
            weights,
            pages,
            table,
            requests,
            visible,
            page_size,
            max_positions,
            width,
            first,
            live,
            positions=candidates,
            lengths=lengths,
        )
        if scores is None:
            raise RuntimeError(
                "the row-parallel indexer's scorer rejected operands its gate accepted"
            )
        if publish is not None:
            publish(scores, first, lengths)
        select(scores, local[:live], first, lengths)
    if tp == 1:
        return local
    if gather is None:
        raise ValueError("rowpar_decode needs a gather for tp > 1")
    full = gather(local)
    if full.shape != (tp * m, top_k):
        raise RuntimeError(
            f"row-parallel indexer all-gather returned {tuple(full.shape)}, not {(tp * m, top_k)}"
        )
    return full[:b]
