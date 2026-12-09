# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the moe_pair_reduce entry: the per-token fixed-order fp32 sum of the pick rows plus the addend, one bf16
rounding, bitwise its reference (the entry's contract: fp32 adds in increasing sorted position, no atomics).

Positions are a random routing's (about half the picks local, as on one EP rank of two), rows and addend random fp32.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.moe_pair_reduce import (  # noqa: E501
    moe_pair_reduce,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's ported decode MoE kernels",
)


@pytest.mark.parametrize(
    "cell", moe_pair_reduce.CELLS, ids=[c.why[:44] for c in moe_pair_reduce.CELLS]
)
def test_moe_pair_reduce_cells(cell, certifying):  # noqa: F811
    certifying(moe_pair_reduce)
    s = cell.spec
    gen = gen_for(cell)
    t, k, d = s["t"], s["top_k"], s["hidden"]
    ids = torch.stack(
        [torch.randperm(384, generator=gen, device=DEV)[:k] for _ in range(t)]
    ).reshape(-1)
    key = torch.where(ids < 192, ids, torch.full_like(ids, 192))
    order = torch.sort(key, stable=True).indices
    n = int((key < 192).sum())
    pos = torch.full((t * k,), -1, dtype=torch.int32, device=DEV)
    pos[order[:n]] = torch.arange(n, dtype=torch.int32, device=DEV)
    rows = torch.randn(t * k, d, generator=gen, device=DEV)
    add = torch.randn(t, d, generator=gen, device=DEV)
    y = moe_pair_reduce(pos, rows, add, k)
    assert y.dtype == torch.bfloat16 and y.shape == (t, d)
    assert torch.equal(y, moe_pair_reduce.reference(pos, rows, add, k))
