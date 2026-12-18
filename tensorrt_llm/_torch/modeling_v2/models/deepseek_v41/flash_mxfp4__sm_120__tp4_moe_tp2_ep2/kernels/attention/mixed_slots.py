# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mixed decode's compressed-row slots: every query's index selections (compressed positions) mapped through the
KV owner's GLOBAL page table into flat rows of its packed compressed pool (the op's "main" pool), as int32 (``-1``
masks a slot: a selection past the query's visible rows, a request outside the table, an unmapped page or a row
outside the pool).

One program per query, one launch per layer group of a generation step (the layers sharing a KV owner and its
selections read the same slots).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The page-table geometry and the pool rows change between steps: no value specialization (a new variant would
# compile mid-serving).
_RUNTIME = [
    "topk_stride",
    "table_stride",
    "table_rows",
    "table_cols",
    "rid_stride",
    "visible_stride",
    "capacity",
]


@triton.jit(do_not_specialize=_RUNTIME)
def _mixed_main_slots_kernel(
    topk_ptr,
    topk_stride,
    table_ptr,
    table_stride,
    table_rows,
    table_cols,
    rid_ptr,
    rid_stride,
    visible_ptr,
    visible_stride,
    out_ptr,
    capacity,
    K: tl.constexpr,
    RPP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < K
    p = tl.load(topk_ptr + q * topk_stride + cols, mask=live, other=-1).to(tl.int64)
    request = tl.load(rid_ptr + q * rid_stride).to(tl.int64)
    visible = tl.load(visible_ptr + q * visible_stride).to(tl.int64)
    logical = tl.maximum(p, 0)
    blk = logical // RPP
    # a request outside the table reads no page (the op refuses it; a served call that bypasses the check gets -1)
    known = (request >= 0) & (request < table_rows)
    inside = live & known & (p >= 0) & (p < visible) & (blk < table_cols)
    page = tl.load(
        table_ptr + tl.where(known, request, 0) * table_stride + tl.minimum(blk, table_cols - 1),
        mask=inside,
        other=-1,
    ).to(tl.int64)
    slot = page * RPP + logical % RPP
    ok = inside & (page >= 0) & (slot < capacity)
    tl.store(out_ptr + q * K + cols, tl.where(ok, slot, -1).to(tl.int32), mask=live)


def mixed_main_slots(
    topk: torch.Tensor,
    table: torch.Tensor,
    rid: torch.Tensor,
    visible: torch.Tensor,
    rows_per_page: int,
    capacity: int,
) -> torch.Tensor:
    """int32 `[n, k]` flat main-pool rows of `topk [n, k]` (-1: none)."""
    n, k = topk.shape
    out = torch.empty((n, k), dtype=torch.int32, device=topk.device)
    if n:
        _mixed_main_slots_kernel[(n,)](
            topk,
            topk.stride(0),
            table,
            table.stride(0),
            table.shape[0],
            table.shape[1],
            rid,
            rid.stride(0),
            visible,
            visible.stride(0),
            out,
            capacity,
            K=k,
            RPP=rows_per_page,
            BLOCK=triton.next_power_of_2(k),
            num_warps=4,
        )
    return out
