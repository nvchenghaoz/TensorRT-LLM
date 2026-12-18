# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_indexer_rowpar` (the row-parallel decode indexer: paged FP4 scores, the candidate source's block
publication, the CUDA radix decode Top-K) against the dense fp32 oracle, rank by rank of the simulated TP group.

Band. The kernel computes the reference's own per-key function: every E2M1 x UE8M0 product is exact, the 128-term dot
and the 32-head sum `relu(s_h) * w_h` accumulate in FP32 in the kernel's order. The old SM120 stack measured the
scores of this kernel within `2 * H * 2^-24 * sum_h |relu(s_h) w_h|` of an FP64-dot reference
(`test_paged_decode_scores_and_selection`), so two positions swap only where their scores tie to ~1e-6 relative at the
k-th pick. Gate: the unreachable (-1) picks agree exactly, and at least 99% of the reference's picks are the op's
(random keys put a handful of such near-ties among 512 picks of thousands; the dense DeepGEMM path's gate is 97%).
The candidate counts are exact (the newest block is always in, the rest are whole blocks), the published positions
gated the same way.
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
from _v41_util import overlap  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_indexer_rowpar import (  # noqa: E501
    csa2_indexer_rowpar,
    row_split,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the SM120 decode indexer",
)


@pytest.mark.parametrize(
    "cell", csa2_indexer_rowpar.CELLS, ids=[c.why[:48] for c in csa2_indexer_rowpar.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_rowpar)
    s = cell.spec
    cand = s.get("source") or s.get("consumer")
    args = decode_step(
        s["ratio"], s["rows"], CAND_MAX_SEQ if cand else MAX_SEQ, cell.seed_base() % 1000
    )
    n, tp = s["rows"], s["tp"]
    want, cands = (WANT if s.get("source") else None), None
    if s.get(
        "consumer"
    ):  # the source's full publication of these rows (its reference), other queries
        cands = csa2_indexer_rowpar.reference(*args, 1, 0, WANT)[1]
        q = decode_step(s["ratio"], n, CAND_MAX_SEQ, cell.seed_base() % 1000 + 1)[0]
        args = (q, *args[1:])
    gathered = []
    for rank in range(tp):
        m, first, live = row_split(n, tp, rank)
        got, pub = csa2_indexer_rowpar(*args, tp, rank, want, cands)
        ref, ref_pub = csa2_indexer_rowpar.reference(*args, tp, rank, want, cands)
        assert got.shape == (m, TOPK)
        gate(got, ref)
        assert bool((got[live:] == -1).all()), "rows past the step are -1"
        gathered.append(got)
        if want is None:
            assert pub is None
            continue
        assert torch.equal(pub[2], ref_pub[2]), (
            "the candidate counts agree (only this rank's rows published)"
        )
        assert overlap(pub[0], ref_pub[0]) >= OVERLAP
    assert torch.cat(gathered)[:n].shape == (n, TOPK)
