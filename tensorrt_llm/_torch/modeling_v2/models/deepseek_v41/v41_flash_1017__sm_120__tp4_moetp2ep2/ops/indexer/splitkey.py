# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-key CSA2 decode indexer: each TP rank scores 1/tp of every decode row's keys.

With few decode rows the row split (``rowpar.py``) leaves most ranks idle, and every rank scoring
every key of every row makes a long context cost the full key range per rank. Here every rank keeps
every row and takes its share of the source columns (the logical positions ``[0, max_positions)``, or
a candidate consumer's published candidate columns), dealt in tiles of ``scores.DECODE_BLOCK``: tile
``t`` belongs to rank ``t % tp`` (``scores.py``, key split), so any visible prefix splits evenly and
each rank's visible columns are a prefix of its own columns.

Per rank: the paged FP32 scores of its columns (the same per-key arithmetic as unsplit, so bitwise
the same values), the exact decode top-k of each row over its columns, and ``pack``: the selected
positions and their FP32 score bits, int32 ``[b, 2 * top_k]`` (unselected or ``-inf`` entries are
position ``-1``, score ``-inf``). The ranks all-gather the packs in rank order; every rank then
``unpack``s the ``tp * top_k`` candidates of each row and runs the exact top-k over them, mapped to
positions (ascending, ``-1`` tail: the CSA2 output contract). The global top-k set is the top-k of
the union of the per-rank top-k sets (each of its members is in its own rank's top-k), so the merge
selects the same set as one rank scoring every key; ties at the k-th score may resolve differently,
as between any two exact Top-K launches. Every rank runs the same merge on the same gathered bytes,
so all ranks hold the identical ``[b, top_k]``.

Every shape is a host integer of (b, tp, width, top_k): a CUDA graph captured at a padded decode
batch replays with exactly its captured shapes, and the all-gather is equal-sized.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from . import scores as _scores

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installations
    triton = None
    tl = None


if triton is not None:

    @triton.jit(do_not_specialize=["row0", "split_rank", "sel_ptr", "scores_ptr", "pos_ptr"])
    def _pack_kernel(
        scores_ptr,
        sel_ptr,
        pos_ptr,
        out_ptr,
        row0,
        width,
        src_width,
        split_tp,
        split_rank,
        s_stride,
        sel_stride,
        pos_stride,
        out_stride,
        K: tl.constexpr,
        KP: tl.constexpr,
        BC: tl.constexpr,
        HAS_POS: tl.constexpr,
    ):
        """One program per row i: selected output columns -> (position, FP32 score bits)."""
        i = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, KP)
        jm = j < K
        c = tl.load(sel_ptr + i * sel_stride + j, mask=jm, other=-1).to(tl.int64)
        ok = jm & (c >= 0) & (c < width)
        cs = tl.where(ok, c, 0)
        s = tl.load(scores_ptr + i * s_stride + cs, mask=ok, other=float("-inf"))
        sc = ((cs // BC) * split_tp + split_rank) * BC + cs % BC
        ok = ok & (s > float("-inf")) & (sc < src_width)
        if HAS_POS:
            p = tl.load(pos_ptr + (row0 + i) * pos_stride + sc, mask=ok, other=-1).to(tl.int64)
        else:
            p = sc
        ok = ok & (p >= 0)
        base = out_ptr + i * out_stride
        tl.store(base + j, tl.where(ok, p, -1).to(tl.int32), mask=jm)
        bits = tl.where(ok, s, float("-inf")).to(tl.int32, bitcast=True)
        tl.store(base + K + j, bits, mask=jm)

    @triton.jit
    def _unpack_kernel(
        full_ptr,
        scores_ptr,
        pos_ptr,
        rows,
        full_stride,
        s_stride,
        p_stride,
        K: tl.constexpr,
        KP: tl.constexpr,
    ):
        """Program (i, r): rank r's pack of row i -> columns [r*K, (r+1)*K) of row i."""
        i = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)
        j = tl.arange(0, KP)
        jm = j < K
        src = full_ptr + (r * rows + i) * full_stride
        p = tl.load(src + j, mask=jm, other=-1)
        bits = tl.load(src + K + j, mask=jm, other=0)
        tl.store(pos_ptr + i * p_stride + r * K + j, p, mask=jm)
        tl.store(scores_ptr + i * s_stride + r * K + j, bits.to(tl.float32, bitcast=True), mask=jm)


def _use_triton(t: torch.Tensor) -> bool:
    return triton is not None and t.is_cuda


def pack(
    scores: torch.Tensor,
    selected: torch.Tensor,
    tp: int,
    rank: int,
    width: int,
    candidates: Optional[torch.Tensor] = None,
    row0: int = 0,
) -> torch.Tensor:
    """int32 ``[b, 2 * top_k]``: the positions of this rank's ``selected`` output columns (int32
    ``[b, top_k]``, -1 allowed) of ``scores`` (FP32 ``[b, split width]``), then their FP32 score bits.
    Positions are source columns (``width`` of them), or ``candidates[row0 + i, column]``; entries
    that are not selected, out of range or score ``-inf`` are ``-1`` / ``-inf``."""
    rows, top_k = selected.shape
    out = torch.empty((rows, 2 * top_k), dtype=torch.int32, device=scores.device)
    if rows == 0:
        return out
    if _use_triton(scores):
        _pack_kernel[(rows,)](
            scores,
            selected,
            candidates if candidates is not None else selected,
            out,
            int(row0),
            int(scores.shape[1]),
            int(width),
            int(tp),
            int(rank),
            int(scores.stride(0)),
            int(selected.stride(0)),
            int(candidates.stride(0)) if candidates is not None else 0,
            int(out.stride(0)),
            K=top_k,
            KP=triton.next_power_of_2(top_k),
            BC=_scores.DECODE_BLOCK,
            HAS_POS=candidates is not None,
            num_warps=4,
        )
        return out
    c = selected.long()
    ok = (c >= 0) & (c < scores.shape[1])
    cs = torch.where(ok, c, 0)
    s = scores.float().gather(1, cs)
    sc = _scores.split_columns(cs, tp, rank)
    ok &= (s > float("-inf")) & (sc < width)
    if candidates is not None:
        p = candidates[row0 : row0 + rows].long().gather(1, sc.clamp(max=width - 1))
    else:
        p = sc
    ok &= p >= 0
    out[:, :top_k] = torch.where(ok, p, -1).to(torch.int32)
    out[:, top_k:] = torch.where(ok, s, float("-inf")).view(torch.int32)
    return out


def unpack(full: torch.Tensor, tp: int, rows: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-order gathered packs ``[tp * rows, 2 * top_k]`` -> (FP32 scores, int32 positions), each
    ``[rows, tp * top_k]``: column ``r * top_k + j`` is entry ``j`` of rank ``r``."""
    device = full.device
    scores = torch.empty((rows, tp * top_k), dtype=torch.float32, device=device)
    positions = torch.empty((rows, tp * top_k), dtype=torch.int32, device=device)
    if rows == 0:
        return scores, positions
    if _use_triton(full):
        _unpack_kernel[(rows, tp)](
            full,
            scores,
            positions,
            int(rows),
            int(full.stride(0)),
            int(scores.stride(0)),
            int(positions.stride(0)),
            K=top_k,
            KP=triton.next_power_of_2(top_k),
            num_warps=4,
        )
        return scores, positions
    view = full.view(tp, rows, 2, top_k).permute(1, 2, 0, 3)  # [rows, 2, tp, k]
    positions.copy_(view[:, 0].reshape(rows, tp * top_k))
    scores.copy_(view[:, 1].reshape(rows, tp * top_k).view(torch.float32))
    return scores, positions


def splitkey_decode(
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
    select: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    merge: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    candidates: Optional[torch.Tensor] = None,
    counts: Optional[torch.Tensor] = None,
    scorer: Callable[..., Optional[torch.Tensor]] = _scores.paged_decode_scores,
) -> torch.Tensor:
    """Top-k of decode rows ``[row_start, row_end)`` -> int32 ``[b, top_k]``, identical on every rank.

    Inputs as ``rowpar.rowpar_decode``; ``candidates`` (int32 [count, cw], ascending, -1 tail) with
    ``counts`` (int32 [count], the leading valid columns): a candidate consumer's published positions.

    ``select(scores, out, lengths)``: the exact top-k columns (unordered, -1 allowed) of FP32
    ``scores`` [b, split width] over each row's leading ``lengths`` columns into ``out`` [b, top_k].
    ``merge(scores, positions, out)``: the exact top-k of FP32 ``scores`` [b, tp * top_k] mapped to
    ``positions`` into ``out`` [b, top_k] with the CSA2 output contract. ``gather(pack [b, 2 * top_k])
    -> [tp * b, 2 * top_k]``: the rank-order all-gather (required when ``tp > 1``).
    """
    b = row_end - row_start
    if b <= 0:
        raise ValueError("splitkey_decode needs at least one decode row")
    if (candidates is None) != (counts is None):
        raise ValueError("splitkey_decode takes candidates together with their counts")
    width = int(candidates.shape[1]) if candidates is not None else int(max_positions)
    device = q_data.device
    lengths = torch.empty((b,), dtype=torch.int32, device=device)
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
        row_start,
        b,
        positions=candidates,
        lengths=lengths,
        split=(tp, rank),
        limits=counts,
    )
    if scores is None:
        raise RuntimeError("the split-key indexer's scorer rejected operands its gate accepted")
    local = torch.empty((b, top_k), dtype=torch.int32, device=device)
    select(scores, local, lengths)
    packed = pack(scores, local, tp, rank, width, candidates, row_start)
    if tp > 1:
        if gather is None:
            raise ValueError("splitkey_decode needs a gather for tp > 1")
        full = gather(packed)
        if full.shape != (tp * b, 2 * top_k):
            raise RuntimeError(
                f"split-key indexer all-gather returned {tuple(full.shape)}, "
                f"not {(tp * b, 2 * top_k)}"
            )
    else:
        full = packed
    merged_scores, merged_positions = unpack(full, tp, b, top_k)
    out = torch.empty((b, top_k), dtype=torch.int32, device=device)
    merge(merged_scores, merged_positions, out)
    return out
