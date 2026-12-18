# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for `csa2_indexer_splitkey` (one rank's key share: paged FP4 scores, CUDA radix decode Top-K, pack) and
`csa2_indexer_splitkey_merge` (unpack, Top-K of the ranks' candidates, mapped finalize), on a simulated TP group of 4.

Each rank's pack is gated against its reference (the dense fp32 scores of its columns below each row's limit) as the
row-parallel test gates its picks, and for the same reason (`test_modeling_v2_csa2_indexer_rowpar`): the per-key
scores are one FP32 computation, so positions swap only at near-ties of the k-th score; the unused (-1) entries agree
exactly and at least 99% of the reference's positions are the op's. The ranks' packs, concatenated in rank order (what
the all-gather returns), are then merged; the merge only moves bits and selects, so it equals its reference exactly
(random FP4 keys give no two equal FP32 scores in a row), and the merged picks are gated against one rank scoring
every key (`csa2_indexer_rowpar`'s reference with one rank) like a rank's pack.
"""

import pytest
import torch

__extra_import_path__ = [
    ".",
    "../../..",
    "../../../../..",
]  # _tp_decode_step; _v41_util; _validating
from _tp_decode_step import (  # noqa: E402
    CAND_MAX_SEQ,
    MAX_SEQ,
    OVERLAP,
    TOPK,
    WANT,
    decode_step,
    gate,
)
from _v41_util import DEV, overlap  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_indexer_rowpar import (  # noqa: E501
    csa2_indexer_rowpar,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_indexer_splitkey import (  # noqa: E501
    csa2_indexer_splitkey,
    csa2_indexer_splitkey_merge,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the SM120 decode indexer",
)
TP = 4


def _positions(pack: torch.Tensor) -> torch.Tensor:
    """A pack's positions, ascending per row, -1 last (the pack's order is the radix Top-K's)."""
    pos = pack[:, :TOPK].long()
    pos = torch.where(pos >= 0, pos, torch.iinfo(torch.int64).max).sort(dim=1).values
    return torch.where(pos == torch.iinfo(torch.int64).max, -1, pos).int()


def _random_packs(rows: int, short: bool, gen: torch.Generator) -> torch.Tensor:
    """Rank-order packs of `rows` rows: distinct positions with random scores, row 0 short (-1 / -inf tail)."""
    full = torch.empty(TP * rows, 2 * TOPK, dtype=torch.int32, device=DEV)
    for r in range(rows):
        pos = (
            torch.randperm(TP * 4 * TOPK, generator=gen, device=DEV)[: TP * TOPK]
            .int()
            .view(TP, TOPK)
        )
        sc = torch.randn(TP, TOPK, generator=gen, device=DEV)
        if short and r == 0:
            pos[:, TOPK // 8 :] = -1
            sc[:, TOPK // 8 :] = float("-inf")
        for k in range(TP):
            full[k * rows + r, :TOPK] = pos[k]
            full[k * rows + r, TOPK:] = sc[k].view(torch.int32)
    return full


_CELLS = [("splitkey", c) for c in csa2_indexer_splitkey.CELLS] + [
    ("merge", c) for c in csa2_indexer_splitkey_merge.CELLS
]


@pytest.mark.parametrize("op, cell", _CELLS, ids=[f"{o}-{c.why[:44]}" for o, c in _CELLS])
def test_certified_cells(op, cell, certifying):  # noqa: F811
    s = cell.spec
    if op == "merge":
        certifying(csa2_indexer_splitkey_merge)
        full = _random_packs(
            s["rows"], s.get("short", False), torch.Generator(device=DEV).manual_seed(7)
        )
        got = csa2_indexer_splitkey_merge(full, s["tp"], TOPK)
        assert torch.equal(got, csa2_indexer_splitkey_merge.reference(full, s["tp"], TOPK))
        return
    certifying(csa2_indexer_splitkey)
    consumer = s.get("consumer", False)
    seed = cell.seed_base() % 1000
    args = decode_step(s["ratio"], s["rows"], CAND_MAX_SEQ if consumer else MAX_SEQ, seed)
    cands = None
    if consumer:  # the source's full publication of these rows (its reference), other queries
        cands = csa2_indexer_rowpar.reference(*args, 1, 0, WANT)[1]
        args = (decode_step(s["ratio"], s["rows"], CAND_MAX_SEQ, seed + 1)[0], *args[1:])
    packs = []
    for rank in range(TP):
        got = csa2_indexer_splitkey(*args, TP, rank, cands)
        ref = csa2_indexer_splitkey.reference(*args, TP, rank, cands)
        assert got.shape == (s["rows"], 2 * TOPK) and got.dtype == torch.int32
        gate(_positions(got), _positions(ref))
        packs.append(got)
    merged = csa2_indexer_splitkey_merge(torch.cat(packs), TP, TOPK)
    whole = csa2_indexer_rowpar.reference(*args, 1, 0, None, cands)[0]
    gate(merged, whole)
    assert overlap(merged, whole) >= OVERLAP
