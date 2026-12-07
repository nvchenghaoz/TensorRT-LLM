# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for `csa2_fa2_context` (SM120 CSA2 attention of context chunks: the rows each query reads, dequantized to
BF16, FlashInfer FA2 over one-row pages, the sink from the LSE) against the fp32 attention over the dequantized rows.

Band: the dequantized rows are exact in bf16, so the op differs from the reference by FA2's bf16 probabilities
(2^-9 relative each) and its accumulation order, then one bf16 rounding of each output. An output element is a
probability-weighted mean of unit-scale values, so those errors are a few 2^-9 of the row's largest output; the gate
is 12 bf16 ulps (2^-8) of each 512-wide row's largest magnitude per element and 3 ulps relative RMS. A query that
reads no row returns exactly zero (the sink's value).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _context_step import SCALE, TOPK, WIN, H, _step  # noqa: E402
from _v41_util import DEV  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_fa2_attention import (  # noqa: E501
    csa2_fa2_context,
    csa2_fa2_plan,
    csa2_fa2_workspace,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the SM120 ModelCore's attention (FlashInfer FA2 on SM120)",
)


def _run(op, cell, reqs):
    s = cell.spec
    args = _step(cell, reqs, s["ratio"], s.get("hole", False), s.get("empty", False))
    n, width = args[0].shape[0], WIN + (TOPK if s["ratio"] else 0)
    plan = csa2_fa2_plan(n, H, width, SCALE, csa2_fa2_workspace(DEV))
    got = op(*args, plan)
    ref = op.reference(*args, plan)
    assert got.dtype == torch.bfloat16 and got.shape == args[0].shape
    assert_within_ulp(got, ref, element_ulp=12, rms_ulp=3)
    if s.get("empty"):
        assert not bool(got[-1].any()), "a query that reads no row returns the sink's zero value"


@pytest.mark.parametrize(
    "cell", csa2_fa2_context.CELLS, ids=[c.why[:44] for c in csa2_fa2_context.CELLS]
)
def test_context_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_fa2_context)
    _run(csa2_fa2_context, cell, list(cell.spec["reqs"]))
