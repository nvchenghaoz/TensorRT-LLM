# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 decode indexer scores read in place from the paged FP4 index keys (Triton).

Ported from the cz-inference-engine DeepSeek-V4.1 recipe's packed paged scoring kernel
(``_index_paged_kernel`` with ``PACKED`` and ``fp4_rows_tile``), keeping the arithmetic of this
target's current SM120 path (DeepGEMM's FP4 MQA logits) instead of the recipe's BF16 roundings:

    s_h   = q_h . k              FP32 dot of the decoded rows (tl.dot over the 128 dims)
    score = sum_h relu(s_h) * w_h   FP32 throughout

Rows are TensorRT-LLM's CSA2 index format (``quantization.py``, ``"index"``): 64 bytes of E2M1
codes (element 2j in the low nibble of byte j) and four UE8M0 scale bytes, one per 32 elements. A
row decodes to ``e2m1(code) * 2^(byte - 127)``, exact in BF16. Every product of two decoded
values is exact, so the dot equals the exact sum whenever that fits FP32's significand; the head
sum is an FP32 reduction in Triton's order (a reordered accumulation against DeepGEMM).

Queries are the packed ``index_q`` (int8 [count, H, 64] + UE8M0 [count, H, 4] or int32 [count, H])
and decode in-kernel. Keys are read from the native page-footer index pages
(``CSA2CacheManager.get_index_pages``: ``[pages, 64, 1, 68]``, each 64-row page holding 64 x 64
code bytes then 64 x 4 scale bytes): logical position -> owner page table -> slot -> (page, row),
as ``gather_prefix_keys_`` maps them. Column ``j`` of a row is logical position ``j`` or, for a
candidate consumer, the published candidate position ``positions[row, j]``. Positions that are
negative, not visible, past ``max_positions``, unmapped or past the pool score ``-inf``; a tile
with no valid column reads no keys, so the static decode width (``max_positions``) costs scoring
time only for the visible prefix.

Key split (``split=(tp, rank)``, the split-key decode of ``splitkey.py``): the source columns (the
logical positions or the candidate columns) are dealt to the ranks in tiles of ``DECODE_BLOCK``,
tile ``t`` to rank ``t % tp``, and output column ``j`` of rank ``rank`` is source column
``((j // DECODE_BLOCK) * tp + rank) * DECODE_BLOCK + j % DECODE_BLOCK``. Any visible prefix is
then shared evenly (to within a tile) and each rank's visible columns stay a prefix of its own.
Every score is the same per-(row, key) computation as without the split, so it is bitwise equal.

``paged_decode_scores`` returns ``None`` when the route does not apply (no Triton or CUDA, other
dtypes or layouts), so callers keep their path.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installations
    triton = None
    tl = None

INDEX_DIM = 128
INDEX_CODE_BYTES = INDEX_DIM // 2
INDEX_PAGE_ROWS = 64
INDEX_ROW_BYTES = INDEX_CODE_BYTES + 4
# The recipe's packed decode configuration: 64 keys per program, two warps.
DECODE_BLOCK = 64
DECODE_WARPS = 2

if triton is not None:

    @triton.jit
    def _fp4_rows(p_ptr, code_off, scale_word, rmask, D: tl.constexpr, ALIGN: tl.constexpr):
        """R packed index rows -> [R, D] BF16 (exact). ``code_off`` [R] int64: byte offsets from
        ``p_ptr`` (multiples of ALIGN >= 4) of each row's D/2 code bytes; ``scale_word`` [R] int32:
        its four UE8M0 bytes (block b in bits 8b..8b+7). Rows where ``rmask`` is False read nothing
        and decode to +0.0. Integer bit decode: the E2M1 value's FP32 bits times the FP32 scale
        2^(byte - 127) (bits ``byte << 23``)."""
        code_off = tl.multiple_of(code_off, ALIGN)
        d = tl.arange(0, D)
        w_ptr = p_ptr.to(tl.pointer_type(tl.int32))
        cw = tl.load(
            w_ptr + (code_off // 4)[:, None] + (d // 8)[None, :], mask=rmask[:, None], other=0
        )
        code = (cw >> ((d % 8) * 4)[None, :]) & 0xF
        sb = (scale_word[:, None] >> ((d // 32) * 8)[None, :]) & 0xFF
        mag = code & 7
        bits = tl.where(mag > 1, (mag << 22) + 0x3F000000, mag * 0x3F000000) | ((code & 8) << 28)
        s = (sb << 23).to(tl.float32, bitcast=True)
        return (bits.to(tl.float32, bitcast=True) * s).to(tl.bfloat16)

    @triton.jit
    def _paged_tile(
        q_ptr,
        qs_ptr,
        w_ptr,
        pages_ptr,
        slot,
        valid,
        g,
        w_stride,
        page_bytes,
        H: tl.constexpr,
        HP: tl.constexpr,
        D: tl.constexpr,
        ALIGN: tl.constexpr,
        QALIGN: tl.constexpr,
    ):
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

    # Pointers and row offsets that differ between ranks, layers and batches are not specialized,
    # so a capture never compiles a variant its eager warmup did not.
    @triton.jit(
        do_not_specialize=[
            "row0",
            "split_rank",
            "table_rows",
            "table_cols",
            "table_stride",
            "q_ptr",
            "qs_ptr",
            "w_ptr",
            "table_ptr",
            "req_ptr",
            "vis_ptr",
            "len_ptr",
            "lim_ptr",
        ]
    )
    def _paged_decode_scores_kernel(
        q_ptr,
        qs_ptr,
        w_ptr,
        pages_ptr,
        table_ptr,
        req_ptr,
        vis_ptr,
        pos_ptr,
        out_ptr,
        len_ptr,
        lim_ptr,
        row0,
        width,
        src_width,
        split_tp,
        split_rank,
        w_stride,
        out_stride,
        pos_stride,
        page_bytes,
        capacity,
        table_rows,
        table_cols,
        table_stride,
        page_size,
        max_positions,
        H: tl.constexpr,
        HP: tl.constexpr,
        D: tl.constexpr,
        BC: tl.constexpr,
        HAS_POS: tl.constexpr,
        WRITE_LEN: tl.constexpr,
        HAS_LIM: tl.constexpr,
        ALIGN: tl.constexpr,
        QALIGN: tl.constexpr,
    ):
        """One program per (output row i, tile of BC columns); output row i is batch row row0 + i.
        Output tile ``cb`` holds source tile ``cb * split_tp + split_rank`` (the key split; tp 1,
        rank 0 without it); source columns at or past ``src_width`` score -inf. With WRITE_LEN, the
        first tile also writes how many of the row's output columns lie below its limit (the visible
        length, or ``lim_ptr``'s with HAS_LIM) clamped to ``[0, src_width]``: without the split,
        ``min(max(limit, 0), width)``."""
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


def triton_available() -> bool:
    return triton is not None


def split_width(width: int, tp: int) -> int:
    """Output columns of one rank under the key split of ``width`` source columns over ``tp`` ranks:
    ``ceil(ceil(width / DECODE_BLOCK) / tp)`` tiles."""
    return -(-(-(-width // DECODE_BLOCK)) // tp) * DECODE_BLOCK


def split_columns(columns: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """The source columns of output ``columns`` (int64) of rank ``rank`` under the key split."""
    columns = columns.long()
    return ((columns // DECODE_BLOCK) * tp + rank) * DECODE_BLOCK + columns % DECODE_BLOCK


def split_lengths(limits: torch.Tensor, width: int, tp: int, rank: int) -> torch.Tensor:
    """int32: how many output columns of rank ``rank`` lie below each row's ``limits`` (clamped to
    ``[0, width]``) under the key split of ``width`` source columns: the kernel's WRITE_LEN."""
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


def scale_words(q_scale: torch.Tensor, rows: int) -> Optional[torch.Tensor]:
    """UE8M0 query scales (uint8 [..., 4] or int32 words) as contiguous int32 [rows], or None."""
    if q_scale.dtype not in (torch.uint8, torch.int8, torch.int32):
        return None
    words = q_scale.contiguous().view(torch.int32).reshape(-1)
    return words if words.numel() == rows else None


def paged_decode_supported(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    width: int,
    row_end: int,
    positions: Optional[torch.Tensor] = None,
) -> bool:
    """Host-metadata check (no device sync) that ``paged_decode_scores`` serves rows below ``row_end``."""
    if triton is None or not q_data.is_cuda or width <= 0 or width >= (1 << 30):
        return False
    if (
        q_data.dim() != 3
        or q_data.shape[2] != INDEX_CODE_BYTES
        or q_data.dtype not in (torch.int8, torch.uint8)
    ):
        return False
    count, heads = q_data.shape[0], q_data.shape[1]
    if not (1 <= heads <= 64) or row_end > count or not q_data.is_contiguous():
        return False
    if scale_words(q_scale, count * heads) is None:
        return False
    if (
        weights.shape != (count, heads)
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or weights.stride(1) != 1
    ):
        return False
    if (
        pages.dtype != torch.uint8
        or pages.dim() != 4
        or tuple(pages.shape[1:]) != (INDEX_PAGE_ROWS, 1, INDEX_ROW_BYTES)
        or pages.stride(3) != 1
        or pages.stride(1) != INDEX_ROW_BYTES
        or pages.shape[0] == 0
    ):
        return False
    page_bytes = pages.stride(0)
    if (
        _align(pages, page_bytes, INDEX_CODE_BYTES) < 4
        or _align(q_data, INDEX_CODE_BYTES) < 4
        or page_bytes < INDEX_PAGE_ROWS * INDEX_ROW_BYTES
    ):
        return False
    if (
        table.dtype not in (torch.int32, torch.int64)
        or table.dim() != 2
        or (table.shape[1] > 1 and table.stride(1) != 1)
    ):
        return False
    for rows_in in (requests, visible):
        if (
            rows_in.dim() != 1
            or rows_in.shape[0] < row_end
            or rows_in.dtype not in (torch.int32, torch.int64)
            or rows_in.stride(0) != 1
        ):
            return False
    if positions is not None and (
        positions.dim() != 2
        or positions.shape[1] != width
        or positions.shape[0] < row_end
        or positions.dtype not in (torch.int32, torch.int64)
        or (width > 1 and positions.stride(1) != 1)
    ):
        return False
    return True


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
    split: Optional[tuple[int, int]] = None,
    limits: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """FP32 ``[rows, width]`` scores of batch rows ``[row0, row0 + rows)`` over paged FP4 index keys.

    ``q_data`` int8/uint8 [count, H, 64] and ``q_scale`` UE8M0 [count, H, 4] (or int32 [count, H]):
    the packed index queries; ``weights`` [count, H] FP32 or BF16 (the scaled index weights);
    ``pages`` the ``[P, 64, 1, 68]`` native index pages; ``table`` int32/int64 [requests, cols] the
    owner's GLOBAL page table (pages of ``page_size`` logical positions); ``requests`` [count] the
    token -> request row; ``visible`` [count] the visible key counts. Column ``j`` of output row i is
    logical position ``j`` or ``positions[row0 + i, j]`` (int32/int64 [count, width]: published
    candidates, -1 padded). Every column that is not a valid, visible, backed position is ``-inf``.
    ``lengths`` (int32 [rows]): receives each row's visible width ``min(max(visible, 0), width)``
    (dense columns), or with ``limits`` (int32/int64 [count]: the candidate counts) each row's
    ``min(max(limits, 0), width)``.

    ``split=(tp, rank)``: the key split (module docstring). ``width`` stays the source width; the
    output is ``[rows, split_width(width, tp)]`` and ``lengths`` count this rank's output columns
    below the row's limit (``split_lengths``). ``None`` when the route does not apply.
    """
    if (
        rows <= 0
        or row0 < 0
        or not paged_decode_supported(
            q_data, q_scale, weights, pages, table, requests, visible, width, row0 + rows, positions
        )
    ):
        return None
    tp, rank = (int(split[0]), int(split[1])) if split is not None else (1, 0)
    if tp < 1 or not 0 <= rank < tp:
        return None
    if lengths is not None and (
        (positions is not None) != (limits is not None)
        or lengths.dtype != torch.int32
        or lengths.shape != (rows,)
        or not lengths.is_contiguous()
    ):
        return None
    if limits is not None and (
        lengths is None
        or limits.dim() != 1
        or limits.shape[0] < row0 + rows
        or limits.dtype not in (torch.int32, torch.int64)
        or limits.stride(0) != 1
    ):
        return None
    out_width = split_width(width, tp) if split is not None else int(width)
    count, heads = q_data.shape[0], q_data.shape[1]
    words = scale_words(q_scale, count * heads)
    page_bytes = pages.stride(0)
    align = _align(pages, page_bytes, INDEX_CODE_BYTES)
    qalign = _align(q_data, INDEX_CODE_BYTES)
    out = torch.empty((rows, out_width), dtype=torch.float32, device=q_data.device)
    table_rows, table_cols = int(table.shape[0]), int(table.shape[1])
    _paged_decode_scores_kernel[(rows, triton.cdiv(out_width, DECODE_BLOCK))](
        q_data.view(torch.uint8),
        words,
        weights,
        pages,
        table,
        requests,
        visible,
        positions if positions is not None else requests,
        out,
        lengths if lengths is not None else out,
        limits if limits is not None else requests,
        int(row0),
        out_width,
        int(width),
        tp,
        rank,
        int(weights.stride(0)),
        int(out.stride(0)),
        int(positions.stride(0)) if positions is not None else 0,
        int(page_bytes),
        int(pages.shape[0]) * INDEX_PAGE_ROWS,
        table_rows,
        table_cols,
        int(table.stride(0)) if table_rows > 1 else table_cols,
        int(page_size),
        int(max_positions),
        H=heads,
        HP=max(16, triton.next_power_of_2(heads)),
        D=INDEX_DIM,
        BC=DECODE_BLOCK,
        HAS_POS=positions is not None,
        WRITE_LEN=lengths is not None,
        HAS_LIM=limits is not None,
        ALIGN=align,
        QALIGN=qalign,
        num_warps=DECODE_WARPS,
    )
    return out
