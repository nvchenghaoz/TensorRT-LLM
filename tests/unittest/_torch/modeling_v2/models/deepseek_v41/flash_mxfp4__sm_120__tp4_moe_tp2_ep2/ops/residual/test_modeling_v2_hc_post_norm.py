# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's 9..128-row boundary (`ops/residual/hc_post_norm`) against its float64 reference.

The cells straddle the op's launch forms (split-row S = 10 / S = 5, two launches, one program per row). Bands:
* the stream is the engine's post update bit for bit (old-stack measured: bitwise `mhc_post_mapping`), checked against
  the family op `hc_post_mapping`; against float64 one bf16 rounding moves an element by at most 2^-7 of the row's
  largest: 2 units of 2^-8;
* the layer input as K1's (`test_modeling_v2_hc_lagged_layer_input`): 4 units per element, at most 2e-3 of the
  elements (old-stack measured share against the engine's boundary), relative RMS under 0.1 unit;
* every form gives the same bits (one program per row recomputed beside the op's form), and the split form leaves its
  arrival counters at zero (calling it twice gives the same bits).
"""

import pytest
import torch

__extra_import_path__ = [
    "../../..",
    "../../../../..",
    ".",
]  # _v41_util; _validating; _hc_state
from _hc_state import EPS, boundary_state, gate_layer_input  # noqa: E402
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.hc_stream import (  # noqa: E402,E501
    post_norm_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_post_norm import (  # noqa: E402,E501
    hc_counters,
    hc_post_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (  # noqa: E402
    hc_post_mapping,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


@pytest.mark.parametrize("cell", hc_post_norm.CELLS, ids=[c.why[:56] for c in hc_post_norm.CELLS])
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_post_norm)
    s, gen = cell.spec, gen_for(cell)
    x, r, post, comb, pre, w = boundary_state(s["n"], s["d"], gen)
    counters = hc_counters(128, DEV)
    pdl = s.get("pdl", False)
    cur, h = hc_post_norm(x, r, post, comb, pre, w, EPS, counters, pdl)
    again = hc_post_norm(x, r, post, comb, pre, w, EPS, counters, pdl)
    torch.cuda.synchronize()
    assert not bool(counters.any()), "the split form resets its counters"
    assert torch.equal(again[0], cur) and torch.equal(again[1], h)
    rows = post_norm_rows(x, r, post, comb, pre, w, EPS)
    assert torch.equal(rows[0], cur) and torch.equal(rows[1], h), (
        "every launch form gives the same bits"
    )
    assert torch.equal(cur, hc_post_mapping(x, r, post, comb)), (
        "the engine's post update, bit for bit"
    )
    ref_cur, ref_h = hc_post_norm.reference(x, r, post, comb, pre, w, EPS, counters, pdl)
    assert_within_ulp(cur.float(), ref_cur.float(), element_ulp=2.0, rms_ulp=0.1, ulp=2**-8)
    gate_layer_input(h, ref_h)
