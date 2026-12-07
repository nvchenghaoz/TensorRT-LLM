# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs and gate of the TP decode indexer tests (`csa2_indexer_rowpar`, `csa2_indexer_splitkey`); not a test
module. The band is derived in `test_modeling_v2_csa2_indexer_rowpar`."""

import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util
from _v41_util import DEV, overlap, request_index_pools  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E402,E501
    csa2_pack_rows,
)

HEADS, TOPK = 32, 512  # index_n_heads, index_topk
WANT = (8, 2048)  # candidate_block_size, candidate_topk_blocks
MAX_SEQ = 8192  # a generation step's static width: max_seq_len // ratio positions
CAND_MAX_SEQ = 32768  # the candidate cells: rows past 2048 blocks of 8, so the block Top-K selects
OVERLAP = 0.99


def decode_step(ratio: int, n: int, max_seq: int, seed: int):
    """A generation step of `n` requests, one row each: the packed index queries `(data, scales)`, head weights,
    visible lengths, request rows, the index pool and page table, and the position bound. Row 0 sees fewer than
    `TOPK` positions (a -1 tail); the others spread over the step's width."""
    hist = [200] + [(1500 + 2741 * i * (max_seq // MAX_SEQ)) % (max_seq - 64) for i in range(1, n)]
    pool, table = request_index_pools(ratio, [h + 1 for h in hist], seed)
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows = csa2_pack_rows(torch.randn(n * HEADS, 128, generator=g, device=DEV), "index")
    data = rows[:, :64].contiguous().view(torch.int8).view(n, HEADS, 64)
    scales = rows[:, 64:].contiguous().view(n, HEADS, 4)
    w = torch.rand(n, HEADS, generator=g, device=DEV) * 0.1
    vis = ((torch.tensor(hist, device=DEV) + 1) // ratio).contiguous()
    rid = torch.arange(n, device=DEV)
    return (data, scales), w, vis, rid, pool, table, ratio, TOPK, max_seq // ratio


def gate(got, ref):
    assert got.shape == ref.shape and got.dtype == torch.int32
    assert torch.equal(got < 0, ref < 0), "the unreachable picks agree"
    # A rank's share can hold no reachable pick (a row-parallel split of fewer rows than ranks): the -1 pattern above
    # already decides it.
    if (ref >= 0).any():
        assert overlap(got, ref) >= OVERLAP
