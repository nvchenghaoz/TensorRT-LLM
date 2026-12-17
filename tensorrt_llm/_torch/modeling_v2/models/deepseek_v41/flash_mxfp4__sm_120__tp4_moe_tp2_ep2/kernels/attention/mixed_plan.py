# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer flashinfer/mla/_sparse_mla_sm120/ at d84335d8
# (https://github.com/flashinfer-ai/flashinfer, Apache-2.0; Copyright (c) 2026 by FlashInfer team):
# the split planner and the chunk count, for
# what this target runs: 16 query heads (one 16-head tile per CTA), SM120 discrete-memory cards
# (token-major grids), dense rows (no per-token lengths), page size 1, and the decode body picked
# here (`plan`).
"""Launch plan of the SM120 DeepSeek-V4.1 mixed-cache sparse-MLA decode (``native_ops``): host-side planning,
fixed per decode shape.

``sparse_mla_mixed_decode`` (csrc/sparseMlaMixedOp.cpp) reads the CSA2 packed
pools in place: the 528-byte FP8 SWA rows and, on the dual (Full / Reindex / Reuse) layers, the
288-byte FP4 compressed rows. A split call writes fp32 partials, merged by one fp32 merge launch; an
unsplit call writes the output directly. The split count and chunks per CTA are FlashInfer's for the
same call; the decode body is this target's choice (`plan`).

Naming: FlashInfer's planner and the native op call the SWA cache the "main" cache (its ``topk`` is the window rows)
and the compressed cache the "extra" one. This module keeps those names only in ``plan_splits``'s FlashInfer
signature; ``plan`` and the op (``csa2_mixed_decode``) take ``swa_width`` and ``main_width``, where "main" is the
compressed rows.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

HEADS = 16
CANDIDATES_PER_CHUNK = 64  # SWA and compressed chunks alike
MAX_CHUNKS_PER_BLOCK = 16
MAX_SPLITS = 16

# Decode bodies (the op's ``decode_body``; the native op calls the SWA cache its main cache).
BODY_SWA_DEFAULT = 0  # SWA cache only, exact variant `default`
BODY_DUAL_DEFAULT = 1  # SWA + compressed cache, exact variant `default`
BODY_DUAL_SA_PW_LQ_EL = 2  # SWA + compressed cache, exact variant `sa+pw+lq+el` (split calls only)

# Dual calls of at most this many tokens that split take the `sa+pw+lq+el` fold body (faster there); the others the
# `default` body. Both write the same fp32 partials (exact renders).
_DUAL_FOLD_MAX_COUNT = 16


def num_chunks(topk: int, extra_topk: int = 0) -> int:
    """64-candidate chunks of one token (SWA chunks of ``topk`` rows + compressed chunks of ``extra_topk`` rows): the
    bound on the splits."""
    swa = -(-int(topk) // CANDIDATES_PER_CHUNK) if topk else 0
    compressed = -(-int(extra_topk) // CANDIDATES_PER_CHUNK) if extra_topk else 0
    return swa + compressed


def plan_splits(num_tokens: int, topk: int, extra_topk: int, num_sms: int) -> tuple[int, int]:
    """``(num_splits, chunks_per_block)`` of one 16-head decode call on a discrete-memory SM120 card, over ``topk``
    SWA rows and ``extra_topk`` compressed rows per token.

    FlashInfer's split planner with ``num_heads=16``,
    ``head_tiles=1``, ``unified_memory=False``, ``ragged=False``: one chunk never splits; two
    chunks split in two while the unsplit grid is at most a tenth of the SMs; otherwise the fewest
    chunks per CTA whose split grid stays within ~1.15 waves, a full >= 8-chunk grid in the
    smallest of 1 / 2 / 3 splits that fills its waves to 90 %, and the measured overrides (two
    splits for 6 and >= 16 chunks on a quarter-to-half-SM grid, four for 10 chunks on a
    half-to-two-thirds-SM grid). ``chunks_per_block <= 16`` always holds. FlashInfer's guards on its
    ``max_splits`` argument are folded for ``MAX_SPLITS = 16``: at least two splits are always allowed, and
    every override (at most 4 splits) fits.
    """
    num_sms = int(num_sms)
    if num_sms < 1:
        raise ValueError(f"num_sms must be positive, got {num_sms}")
    chunks = num_chunks(topk, extra_topk)
    if chunks < 1:
        raise ValueError("topk (or extra_topk) must select at least one candidate")
    min_splits = -(-chunks // MAX_CHUNKS_PER_BLOCK)
    if min_splits > MAX_SPLITS:
        raise ValueError(
            f"{chunks} chunks need at least {min_splits} splits (at most {MAX_CHUNKS_PER_BLOCK} "
            f"chunks per block), MAX_SPLITS={MAX_SPLITS}"
        )
    base_ctas = int(num_tokens)  # 16 heads = one 16-head CTA per token
    splits = min_splits
    if chunks == 2 and base_ctas * 10 <= num_sms:
        splits = 2
    if chunks > 2:
        grid_cap = num_sms * 23 // 20
        chosen = None
        for cpb in range(1, MAX_CHUNKS_PER_BLOCK + 1):
            s = -(-chunks // cpb)
            if s < min_splits or s > MAX_SPLITS:
                continue
            if base_ctas * s <= grid_cap:
                chosen = s
                break
        if chosen is not None:
            splits = chosen
        elif base_ctas >= num_sms and chunks >= 8:
            for s in (1, 2, 3):
                full_waves = -(-base_ctas * s // num_sms)
                if base_ctas * s * 10 >= 9 * num_sms * full_waves:
                    splits = max(splits, s)
                    break
        if (
            num_sms // 4 <= base_ctas <= num_sms // 2
            and (chunks == 6 or chunks >= 16)
            and min_splits <= 2
        ):
            splits = 2
        elif num_sms // 2 < base_ctas <= num_sms * 2 // 3 and chunks == 10:
            splits = 4
    cpb = -(-chunks // splits)
    splits = -(-chunks // cpb)
    return splits, cpb


@dataclass(frozen=True)
class MixedPlan:
    """One decode shape's launch: the decode body and the split plan."""

    decode_body: int
    num_splits: int
    chunks_per_block: int


def plan(num_tokens: int, swa_width: int, main_width: int, num_sms: int) -> MixedPlan:
    """The launch of one 16-head call over ``swa_width`` window rows and ``main_width`` compressed rows (the op's
    "main" rows; FlashInfer's ``extra_topk``): ``main_width == 0`` is a window-only layer (the SWA-only body).

    Dual calls of at most 16 tokens take the `sa+pw+lq+el` fold render when they split (on any
    card with >= 140 SMs they always do); the fold is built only with fp32 partials, so an
    unsplit dual call keeps the `default` body.
    """
    splits, cpb = plan_splits(num_tokens, swa_width, main_width, num_sms)
    if main_width <= 0:
        body = BODY_SWA_DEFAULT
    elif num_tokens <= _DUAL_FOLD_MAX_COUNT and splits > 1:
        body = BODY_DUAL_SA_PW_LQ_EL
    else:
        body = BODY_DUAL_DEFAULT
    return MixedPlan(body, splits, cpb)


@functools.lru_cache(maxsize=None)
def num_sms(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


__all__ = [
    "BODY_DUAL_DEFAULT",
    "BODY_DUAL_SA_PW_LQ_EL",
    "BODY_SWA_DEFAULT",
    "MixedPlan",
    "HEADS",
    "num_chunks",
    "num_sms",
    "plan",
    "plan_splits",
]
