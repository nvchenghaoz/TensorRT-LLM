# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 decode indexer scores read in place from the paged FP4 index keys (Triton), the key split of the split-key
decode, and the dense finalize of the row-parallel decode.

Ported from the old SM120 stack's `ops/indexer/scores.py` (itself the cz-inference-engine DeepSeek-V4.1 recipe's packed
paged scoring kernel), keeping the arithmetic of the dense SM120 path (DeepGEMM's FP4 MQA logits):

    s_h   = q_h . k                 FP32 dot of the decoded rows (tl.dot over the 128 dims)
    score = sum_h relu(s_h) * w_h   FP32 throughout

Rows are the CSA2 index format: 64 bytes of E2M1 codes (element 2j in the low nibble of byte j) and four UE8M0 scale
bytes, one per 32 elements; a row decodes to `e2m1(code) * 2^(byte - 127)`, exact in BF16, so every product of two
decoded values is exact. Queries are the packed index queries (int8 [count, H, 64] + UE8M0 [count, H, 4]). Keys are
read from the native index pages (`[pages, 64, 1, 68]`: 64 x 64 code bytes then 64 x 4 scale bytes per page): logical
position -> owner page table -> slot -> (page, row). Column `j` of a row is logical position `j` or, for a candidate
consumer, the published candidate position `positions[row, j]`. Positions that are negative, not visible, past
`max_positions`, unmapped or past the pool score -inf; a tile with no valid column reads no keys, so the static decode
width costs scoring time only for the visible prefix.

Key split (`split=(tp, rank)`): the source columns are dealt to the ranks in tiles of `DECODE_BLOCK`, tile `t` to rank
`t % tp`; output column `j` of rank `rank` is source column `((j // DECODE_BLOCK) * tp + rank) * DECODE_BLOCK +
j % DECODE_BLOCK`. Any visible prefix is then shared evenly and each rank's visible columns stay a prefix of its own;
every score is the same per-(row, key) computation as without the split.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

INDEX_DIM = 128
INDEX_CODE_BYTES = INDEX_DIM // 2
INDEX_PAGE_ROWS = 64
INDEX_ROW_BYTES = INDEX_CODE_BYTES + 4
# The recipe's packed decode configuration: 64 keys per program, two warps.
DECODE_BLOCK = 64
DECODE_WARPS = 2
_INT32_MAX = 2**31 - 1


@triton.jit
def _fp4_rows(p_ptr, code_off, scale_word, rmask, D: tl.constexpr, ALIGN: tl.constexpr):
    """R packed index rows -> [R, D] BF16 (exact). `code_off` [R] int64: byte offsets from `p_ptr` (multiples of
    ALIGN >= 4) of each row's D/2 code bytes; `scale_word` [R] int32: its four UE8M0 bytes. Rows where `rmask` is False
    read nothing and decode to +0.0. Integer bit decode: the E2M1 value's FP32 bits times 2^(byte - 127)."""
    code_off = tl.multiple_of(code_off, ALIGN)
    d = tl.arange(0, D)
    w_ptr = p_ptr.to(tl.pointer_type(tl.int32))
    cw = tl.load(w_ptr + (code_off // 4)[:, None] + (d // 8)[None, :], mask=rmask[:, None], other=0)
    code = (cw >> ((d % 8) * 4)[None, :]) & 0xF
    sb = (scale_word[:, None] >> ((d // 32) * 8)[None, :]) & 0xFF
    mag = code & 7
    bits = tl.where(mag > 1, (mag << 22) + 0x3F000000, mag * 0x3F000000) | ((code & 8) << 28)
    s = (sb << 23).to(tl.float32, bitcast=True)
    return (bits.to(tl.float32, bitcast=True) * s).to(tl.bfloat16)


@triton.jit
def _paged_tile(
    q_ptr, qs_ptr, w_ptr, pages_ptr, slot, valid, g, w_stride, page_bytes,
    H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, ALIGN: tl.constexpr, QALIGN: tl.constexpr,
):  # fmt: skip
    slot = tl.where(valid, slot, 0)
    page = slot // 64
    row = slot - page * 64
    base = page * page_bytes
    code_off = base + row * (D // 2)
    sw = tl.load(
        pages_ptr.to(tl.pointer_type(tl.int32)) + (base + 64 * (D // 2) + row * 4) // 4,
        mask=valid,
        other=0,
    )
    kt = _fp4_rows(pages_ptr, code_off, sw, valid, D, ALIGN)  # [BC, D]
    hh = tl.arange(0, HP)
    hm = hh < H
    qrow = g * H + hh
    qsw = tl.load(qs_ptr + qrow, mask=hm, other=0)
    qt = _fp4_rows(q_ptr, qrow * (D // 2), qsw, hm, D, QALIGN)  # [HP, D]
    s = tl.dot(kt, tl.trans(qt))  # [BC, HP] FP32
    wv = tl.load(w_ptr + g * w_stride + hh, mask=hm, other=0.0).to(tl.float32)
    return tl.sum(tl.maximum(s, 0.0) * wv[None, :], axis=1)


# Pointers and row offsets that differ between ranks, layers and batches are not specialized, so a capture never
# compiles a variant its eager warmup did not.
@triton.jit(
    do_not_specialize=[
        "row0", "split_rank", "table_rows", "table_cols", "table_stride", "q_ptr", "qs_ptr", "w_ptr", "table_ptr",
        "req_ptr", "vis_ptr", "len_ptr", "lim_ptr",
    ]
)  # fmt: skip
def _paged_decode_scores_kernel(
    q_ptr, qs_ptr, w_ptr, pages_ptr, table_ptr, req_ptr, vis_ptr, pos_ptr, out_ptr, len_ptr, lim_ptr,
    row0, width, src_width, split_tp, split_rank, w_stride, out_stride, pos_stride, page_bytes, capacity,
    table_rows, table_cols, table_stride, page_size, max_positions,
    H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BC: tl.constexpr, HAS_POS: tl.constexpr,
    WRITE_LEN: tl.constexpr, HAS_LIM: tl.constexpr, ALIGN: tl.constexpr, QALIGN: tl.constexpr,
):  # fmt: skip
    """One program per (output row i, tile of BC columns); output row i is batch row row0 + i. Output tile `cb` holds
    source tile `cb * split_tp + split_rank`; source columns at or past `src_width` score -inf. With WRITE_LEN, the
    first tile also writes how many of the row's output columns lie below its limit (the visible length, or
    `lim_ptr`'s with HAS_LIM) clamped to `[0, src_width]`."""
    i = tl.program_id(0)
    cb = tl.program_id(1)
    g = (row0 + i).to(tl.int64)
    c = cb * BC + tl.arange(0, BC)
    sc = (cb * split_tp + split_rank).to(tl.int64) * BC + tl.arange(0, BC)
    cm = c < width
    sm = cm & (sc < src_width)
    if HAS_POS:
        pos = tl.load(pos_ptr + g * pos_stride + sc, mask=sm, other=-1).to(tl.int64)
    else:
        pos = sc
    req = tl.load(req_ptr + g).to(tl.int64)
    vis = tl.load(vis_ptr + g).to(tl.int64)
    if WRITE_LEN:
        if cb == 0:
            if HAS_LIM:
                lim = tl.load(lim_ptr + g).to(tl.int64)
            else:
                lim = vis
            v = tl.minimum(tl.maximum(lim, 0), src_width)
            tiles = v // BC
            full = (tiles - split_rank + split_tp - 1) // split_tp
            part = tl.where(tiles % split_tp == split_rank, v - tiles * BC, 0)
            tl.store(len_ptr + i, tl.minimum(full * BC + part, width).to(tl.int32))
    safe = tl.maximum(pos, 0)
    col = safe // page_size
    valid = sm & (pos >= 0) & (pos < vis) & (pos < max_positions) & (col < table_cols)
    valid = valid & (req >= 0) & (req < table_rows)
    req_c = tl.minimum(tl.maximum(req, 0), table_rows - 1)
    phys = tl.load(table_ptr + req_c * table_stride + col, mask=valid, other=-1).to(tl.int64)
    slot = phys * page_size + (safe - col * page_size)
    valid = valid & (phys >= 0) & (slot < capacity)
    optr = out_ptr + i.to(tl.int64) * out_stride + c
    if tl.max(valid.to(tl.int32), axis=0) > 0:
        acc = _paged_tile(
            q_ptr,
            qs_ptr,
            w_ptr,
            pages_ptr,
            slot,
            valid,
            g,
            w_stride,
            page_bytes,
            H,
            HP,
            D,
            ALIGN,
            QALIGN,
        )
        tl.store(optr, tl.where(valid, acc, float("-inf")), mask=cm)
    else:
        tl.store(optr, tl.full([BC], float("-inf"), tl.float32), mask=cm)


@triton.jit
def _finalize_dense_kernel(sel_ptr, scores_ptr, out_ptr, width, sel_stride, s_stride, out_stride,
                           K: tl.constexpr, KP: tl.constexpr):  # fmt: skip
    """One program per row: the selected dense columns whose score is finite, ascending, then -1."""
    i = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, KP)
    jm = j < K
    c = tl.load(sel_ptr + i * sel_stride + j, mask=jm, other=-1).to(tl.int64)
    ok = jm & (c >= 0) & (c < width)
    s = tl.load(scores_ptr + i * s_stride + tl.where(ok, c, 0), mask=ok, other=float("-inf"))
    ok = ok & (s > float("-inf"))
    v = tl.sort(tl.where(ok, c, 2147483647).to(tl.int32))
    tl.store(out_ptr + i * out_stride + j, tl.where(v == 2147483647, -1, v), mask=jm)


def split_width(width: int, tp: int) -> int:
    """Output columns of one rank under the key split of `width` source columns over `tp` ranks:
    `ceil(ceil(width / DECODE_BLOCK) / tp)` tiles."""
    return -(-(-(-width // DECODE_BLOCK)) // tp) * DECODE_BLOCK


def split_columns(columns: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """The source columns of output `columns` (int64) of rank `rank` under the key split."""
    columns = columns.long()
    return ((columns // DECODE_BLOCK) * tp + rank) * DECODE_BLOCK + columns % DECODE_BLOCK


def split_lengths(limits: torch.Tensor, width: int, tp: int, rank: int) -> torch.Tensor:
    """int32: how many output columns of rank `rank` lie below each row's `limits` (clamped to `[0, width]`) under the
    key split of `width` source columns: the kernel's WRITE_LEN."""
    v = limits.long().clamp(0, width)
    tiles = v // DECODE_BLOCK
    full = (tiles - rank + tp - 1) // tp
    part = torch.where(tiles % tp == rank, v - tiles * DECODE_BLOCK, 0)
    return (full * DECODE_BLOCK + part).clamp(max=split_width(width, tp)).to(torch.int32)


def _align(t: torch.Tensor, *strides: int) -> int:
    """The largest of 16 / 8 / 4 dividing the data pointer and every byte stride (0 when not 4-byte aligned)."""
    a = t.data_ptr() | 16
    for s in strides:
        a |= int(s)
    for v in (16, 8, 4):
        if a % v == 0:
            return v
    return 0


def scale_words(q_scale: torch.Tensor) -> torch.Tensor:
    """UE8M0 query scales (uint8 [..., 4]) as contiguous int32 words, one per (row, head)."""
    return q_scale.contiguous().view(torch.int32).reshape(-1)


def paged_decode_scores(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    page_size: int,
    max_positions: int,
    width: int,
    row0: int,
    rows: int,
    positions: Optional[torch.Tensor] = None,
    lengths: Optional[torch.Tensor] = None,
    split: Optional[tuple] = None,
    limits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP32 `[rows, out width]` scores of batch rows `[row0, row0 + rows)` over paged FP4 index keys (one launch).

    `q_data` int8 [count, H, 64] and `q_scale` UE8M0 uint8 [count, H, 4]: the packed index queries; `weights`
    [count, H] FP32 (the scaled index weights); `pages` the `[P, 64, 1, 68]` native index pages; `table` int32
    [requests, cols] the owner's GLOBAL page table (pages of `page_size` logical positions); `requests` [count] the
    token -> request row; `visible` [count] the visible key counts. Column `j` of output row i is logical position `j`
    or `positions[row0 + i, j]` (int32 [count, width], -1 padded). `lengths` (int32 [rows]) receives each row's
    columns below its limit (the visible length, or `limits[row]`: the candidate counts), under the split.
    `split=(tp, rank)`: the key split; the output is then `[rows, split_width(width, tp)]`.
    """
    tp, rank = (int(split[0]), int(split[1])) if split is not None else (1, 0)
    out_width = split_width(width, tp) if split is not None else int(width)
    heads = q_data.shape[1]
    page_bytes = pages.stride(0)
    out = torch.empty((rows, out_width), dtype=torch.float32, device=q_data.device)
    table_rows, table_cols = int(table.shape[0]), int(table.shape[1])
    _paged_decode_scores_kernel[(rows, triton.cdiv(out_width, DECODE_BLOCK))](
        q_data.view(torch.uint8), scale_words(q_scale), weights, pages, table, requests, visible,
        positions if positions is not None else requests, out, lengths if lengths is not None else out,
        limits if limits is not None else requests, int(row0), out_width, int(width), tp, rank,
        int(weights.stride(0)), int(out.stride(0)), int(positions.stride(0)) if positions is not None else 0,
        int(page_bytes), int(pages.shape[0]) * INDEX_PAGE_ROWS, table_rows, table_cols,
        int(table.stride(0)) if table_rows > 1 else table_cols, int(page_size), int(max_positions),
        H=heads, HP=max(16, triton.next_power_of_2(heads)), D=INDEX_DIM, BC=DECODE_BLOCK,
        HAS_POS=positions is not None, WRITE_LEN=lengths is not None, HAS_LIM=limits is not None,
        ALIGN=_align(pages, page_bytes, INDEX_CODE_BYTES), QALIGN=_align(q_data, INDEX_CODE_BYTES),
        num_warps=DECODE_WARPS,
    )  # fmt: skip
    return out


def paged_operands_aligned(q_data: torch.Tensor, pages: torch.Tensor) -> bool:
    """Whether the kernel's 4-byte word loads of the query codes and the pages are aligned (an `is_valid` check)."""
    return (
        _align(pages, pages.stride(0), INDEX_CODE_BYTES) >= 4
        and _align(q_data, INDEX_CODE_BYTES) >= 4
    )


def finalize_dense(selected: torch.Tensor, scores: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """`out` [rows, k] (may be `selected`): the dense columns of `selected` [rows, k] (-1 allowed) whose `scores`
    [rows, width] entry is finite, ascending, then -1 (the CSA2 output contract), in one launch. The shared mapped
    finalize would need a positions table as wide as the row (the identity here)."""
    rows, k = selected.shape
    if rows:
        _finalize_dense_kernel[(rows,)](
            selected, scores, out, int(scores.shape[1]), int(selected.stride(0)), int(scores.stride(0)),
            int(out.stride(0)), K=k, KP=triton.next_power_of_2(k), num_warps=4,
        )  # fmt: skip
    return out
