# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for `csa2_fi_sparse_prefill` (SM120 CSA2 attention of context tiles of 65 rows or more: FlashInfer's sparse-MLA
direct prefill over the packed pools by int32 slot) against the fp32 attention over the dequantized rows.

The inputs are the FA2 context test's (`_context_step`): the window's flat SWA rows, and the selections mapped through
the owner's page table by `csa2_cake_main_slots.reference` (so a bug of the slot op cannot hide here).

Band (the FA2 path's and the Cake decode's, the same derivation): the dequantized rows are exact in bf16, FlashInfer
rounds the probabilities to bf16 for PV (2^-9 relative each) and accumulates in FP32 in its own order, then one bf16
rounding of each output; an output element is a probability-weighted mean of unit-scale values: 12 units of 2^-8 of
each 512-wide row's largest magnitude per element, 3 units relative RMS. A query that reads no row returns exactly
zero (the sink's value).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _context_step import WIN, H, _step  # noqa: E402
from _v41_util import DEV  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_cake_decode import (  # noqa: E501
    csa2_cake_main_slots,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_fi_sparse_prefill import (  # noqa: E501
    csa2_fi_prefill_plan,
    csa2_fi_sparse_prefill,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="FlashInfer's SM120 sparse-MLA prefill",
)


@pytest.mark.parametrize(
    "cell", csa2_fi_sparse_prefill.CELLS, ids=[c.why[:44] for c in csa2_fi_sparse_prefill.CELLS]
)
def test_fi_sparse_prefill_cells(cell, certifying):  # noqa: F811
    certifying(csa2_fi_sparse_prefill)
    s = cell.spec
    q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, scale = _step(
        cell, list(s["reqs"]), s["ratio"], s.get("hole", False), s.get("empty", False)
    )
    n = q.shape[0]
    main_slots = None
    if ratio:
        main_pool = main_pool.reshape(-1, 288)
        main_slots = csa2_cake_main_slots.reference(
            topk, main_table, rid, visible, WIN // ratio, main_pool.shape[0]
        )
    plan = csa2_fi_prefill_plan(n, H, WIN, 0 if main_slots is None else main_slots.shape[1], DEV)
    args = (q, sink, swa_pool, swa_rows.int(), main_pool, main_slots, scale, plan)
    got = csa2_fi_sparse_prefill(*args)
    ref = csa2_fi_sparse_prefill.reference(*args)
    assert got.dtype == torch.bfloat16 and got.shape == q.shape
    assert_within_ulp(got, ref, element_ulp=12, rms_ulp=3)
    if s.get("empty"):
        assert not bool(got[-1].any()), "a query that reads no row returns the sink's zero value"
