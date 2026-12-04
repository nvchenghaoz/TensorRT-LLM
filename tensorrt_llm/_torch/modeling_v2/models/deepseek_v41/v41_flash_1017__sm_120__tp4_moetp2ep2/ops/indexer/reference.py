# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch references of the row-parallel decode indexer (tests; not on the serving path). CPU or CUDA.

``decode_rows``: packed CSA2 index rows -> BF16 (``e2m1 * 2^(byte - 127)``, byte 0 -> scale 0).
``paged_decode_scores``: the scores of ``scores.paged_decode_scores`` (FP64 dots rounded once to
FP32, then ``sum_h relu(s_h) * w_h`` in FP32). ``select``: the exact top-k set with the CSA2 output
contract (ascending positions, then ``-1`` for every selected ``-inf`` column); ties at the k-th
score go to the lowest columns.
"""

from __future__ import annotations

from typing import Optional

import torch

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def decode_rows(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """uint8/int8 [..., 64] E2M1 codes (element 2j low nibble of byte j) + UE8M0 uint8 [..., 4] -> BF16 [..., 128]."""
    codes = codes.view(torch.uint8)
    nib = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(_E2M1, device=codes.device)[nib]
    s = (scale.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    return (values * s.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def slots(
    table: torch.Tensor,
    requests: torch.Tensor,
    page_size: int,
    max_positions: int,
    capacity: int,
    positions: torch.Tensor,
) -> torch.Tensor:
    """int64 index-row slots of logical ``positions`` [rows, W] of ``requests`` [rows]; -1 where unbacked
    (``gather_prefix_keys_``'s mapping)."""
    positions = positions.long()
    requests = requests.long()[:, None].expand_as(positions)
    column = positions.clamp_min(0) // page_size
    rows, cols = table.shape
    valid = (
        (positions >= 0)
        & (positions < max_positions)
        & (column < cols)
        & (requests >= 0)
        & (requests < rows)
    )
    physical = table.long()[requests.clamp(0, max(rows - 1, 0)), column.clamp(0, max(cols - 1, 0))]
    slot = physical * page_size + positions.clamp_min(0) - column * page_size
    valid &= (physical >= 0) & (slot < capacity)
    return torch.where(valid, slot, -1)


def read_rows(pages: torch.Tensor, slot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [..., 64], scale bytes uint8 [..., 4]) of index rows ``slot`` in ``[P, 64, 1, 68]`` pages
    (64 x 64 code bytes then 64 x 4 scale bytes per page); zero where ``slot < 0``."""
    page_bytes = pages.stride(0)
    flat = pages.as_strided((pages.shape[0] * page_bytes,), (1,), pages.storage_offset())
    safe = slot.clamp_min(0)
    page, row = safe // 64, safe % 64
    base = page * page_bytes
    data = flat[(base + row * 64)[..., None] + torch.arange(64, device=pages.device)]
    scale = flat[(base + 64 * 64 + row * 4)[..., None] + torch.arange(4, device=pages.device)]
    valid = (slot >= 0)[..., None]
    return torch.where(valid, data, 0), torch.where(valid, scale, 0)


def scores(
    q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """q [m, H, D] BF16, keys [m, W, D] BF16 (row r's own keys), weights [m, H] -> FP32 [m, W]
    (``sum_h relu(q_h . k) * w_h``), -inf where ``valid`` is False. Dots in FP64 rounded once to FP32
    (exact products: equal to any FP32 summation order whenever the exact sum fits FP32)."""
    dots = torch.einsum("mhd,mwd->mhw", q.double(), keys.double()).float()
    acc = (dots.relu() * weights.float()[:, :, None]).sum(1)
    return torch.where(valid, acc, float("-inf"))


def select(
    score: torch.Tensor,
    k: int,
    positions: Optional[torch.Tensor] = None,
    lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """int32 [m, k]: the selected columns of the top-k set (mapped through ``positions`` [m, c] when
    given) in ascending order, then -1 for every selected -inf entry. ``lens`` [m]: columns at or
    past ``lens[r]`` are excluded."""
    m, c = score.shape
    score = score.float()
    if lens is not None:
        score = score.masked_fill(
            torch.arange(c, device=score.device)[None, :] >= lens.reshape(m, 1), float("-inf")
        )
    # A stable descending sort keeps the lowest columns among ties.
    top = torch.sort(score, dim=1, descending=True, stable=True).indices[:, :k]
    finite = score.gather(1, top) > float("-inf")
    values = positions.long().gather(1, top) if positions is not None else top
    values = torch.where(finite, values, torch.iinfo(torch.int64).max).sort(dim=1).values
    out = torch.where(values == torch.iinfo(torch.int64).max, -1, values)
    if out.shape[1] < k:
        out = torch.nn.functional.pad(out, (0, k - out.shape[1]), value=-1)
    return out.to(torch.int32)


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
) -> torch.Tensor:
    """The reference of ``scores.paged_decode_scores`` (same signature): FP32 [rows, out width] of batch
    rows ``[row0, row0 + rows)``; also fills ``lengths`` when given."""
    from . import scores as _scores

    batch = torch.arange(row0, row0 + rows, device=q_data.device)
    count, heads = q_data.shape[0], q_data.shape[1]
    q = decode_rows(q_data, q_scale.contiguous().view(torch.uint8).reshape(count, heads, 4))[batch]
    tp, rank = split if split is not None else (1, 0)
    out_width = _scores.split_width(width, tp) if split is not None else width
    source = _scores.split_columns(torch.arange(out_width, device=q_data.device), tp, rank)
    inside = (source < width)[None, :].expand(rows, -1)
    columns = source[None, :].expand(rows, -1)
    if positions is not None:
        logical = positions[batch].long().gather(1, columns.clamp(max=width - 1))
    else:
        logical = columns
    logical = torch.where(inside, logical, -1)
    slot = slots(table, requests[batch], page_size, max_positions, pages.shape[0] * 64, logical)
    codes, scale = read_rows(pages, slot)
    keys = decode_rows(codes, scale)
    valid = (slot >= 0) & (logical < visible[batch].long()[:, None])
    if lengths is not None:
        limit = (limits if limits is not None else visible)[batch]
        lengths.copy_(_scores.split_lengths(limit, width, tp, rank).clamp(max=out_width))
    return scores(q, keys, weights[batch], valid)
