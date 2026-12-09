# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The split-key decode indexer's pack and unpack (Triton), ported from the old SM120 stack's `ops/indexer/splitkey.py`.

`pack`: one rank's selected output columns of its key-split scores -> int32 `[rows, 2 * top_k]`, the selected
positions (source columns, or a consumer's candidate positions) then their FP32 score bits; entries that are not
selected, out of range or score -inf are position -1, score -inf. `unpack`: the rank-order gathered packs
`[tp * rows, 2 * top_k]` -> FP32 scores and int32 positions `[rows, tp * top_k]`, column `r * top_k + j` entry `j` of
rank `r`. Both move or reinterpret bits only.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .csa2_paged_scores import DECODE_BLOCK


@triton.jit(do_not_specialize=["row0", "split_rank", "sel_ptr", "scores_ptr", "pos_ptr"])
def _pack_kernel(
    scores_ptr, sel_ptr, pos_ptr, out_ptr, row0, width, src_width, split_tp, split_rank, s_stride, sel_stride,
    pos_stride, out_stride, K: tl.constexpr, KP: tl.constexpr, BC: tl.constexpr, HAS_POS: tl.constexpr,
):  # fmt: skip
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
def _unpack_kernel(full_ptr, scores_ptr, pos_ptr, rows, full_stride, s_stride, p_stride,
                   K: tl.constexpr, KP: tl.constexpr):  # fmt: skip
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


def pack(
    scores: torch.Tensor,
    selected: torch.Tensor,
    tp: int,
    rank: int,
    width: int,
    candidates: Optional[torch.Tensor] = None,
    row0: int = 0,
) -> torch.Tensor:
    """int32 `[rows, 2 * top_k]` of this rank's `selected` output columns (int32 `[rows, top_k]`, -1 allowed) of
    `scores` (FP32 `[rows, split width]`): positions (source columns of `width`, or `candidates[row0 + i, column]`),
    then their FP32 score bits."""
    rows, top_k = selected.shape
    out = torch.empty((rows, 2 * top_k), dtype=torch.int32, device=scores.device)
    if rows:
        _pack_kernel[(rows,)](
            scores, selected, candidates if candidates is not None else selected, out, int(row0),
            int(scores.shape[1]), int(width), int(tp), int(rank), int(scores.stride(0)), int(selected.stride(0)),
            int(candidates.stride(0)) if candidates is not None else 0, int(out.stride(0)), K=top_k,
            KP=triton.next_power_of_2(top_k), BC=DECODE_BLOCK, HAS_POS=candidates is not None, num_warps=4,
        )  # fmt: skip
    return out


def unpack(full: torch.Tensor, tp: int, top_k: int) -> tuple:
    """Rank-order gathered packs `[tp * rows, 2 * top_k]` -> (FP32 scores, int32 positions), each
    `[rows, tp * top_k]`."""
    rows = full.shape[0] // tp
    scores = torch.empty((rows, tp * top_k), dtype=torch.float32, device=full.device)
    positions = torch.empty((rows, tp * top_k), dtype=torch.int32, device=full.device)
    if rows:
        _unpack_kernel[(rows, tp)](
            full, scores, positions, int(rows), int(full.stride(0)), int(scores.stride(0)),
            int(positions.stride(0)), K=top_k, KP=triton.next_power_of_2(top_k), num_warps=4,
        )  # fmt: skip
    return scores, positions
