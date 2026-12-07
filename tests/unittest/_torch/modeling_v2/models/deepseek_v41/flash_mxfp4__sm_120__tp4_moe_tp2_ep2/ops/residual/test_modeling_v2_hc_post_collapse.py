# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's stream close (`ops/residual/hc_post_collapse`) against its float64 reference.

Band: the stream and the collapse are each rounded to bf16 from fp32 arithmetic (old-stack measured: bitwise the
engine's `mhc_post_mapping` followed by `mHC.collapse`); against float64 each rounding can move an element by one
ulp, at most 2^-7 of the row's largest: 4 units of 2^-8 per element; such roundings are rare, so the relative RMS
stays under 0.1 unit.
"""

import pytest
import torch

__extra_import_path__ = [
    "../../..",
    "../../../../..",
    ".",
]  # _v41_util; _validating; _hc_state
from _hc_state import boundary_state  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_post_collapse import (  # noqa: E402,E501
    hc_post_collapse,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


@pytest.mark.parametrize(
    "cell", hc_post_collapse.CELLS, ids=[c.why[:56] for c in hc_post_collapse.CELLS]
)
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_post_collapse)
    s, gen = cell.spec, gen_for(cell)
    x, r, post, comb, pre, _ = boundary_state(s["n"], s["d"], gen)
    got = hc_post_collapse(x, r, post, comb, pre)
    ref = hc_post_collapse.reference(x, r, post, comb, pre)
    assert_within_ulp(got.float(), ref.float(), element_ulp=4.0, rms_ulp=0.1, ulp=2**-8)
