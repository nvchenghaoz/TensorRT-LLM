# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's 1..8-row K1 (`ops/residual/hc_lagged_layer_input`) against its float64 reference.

Bands. Both sides round the stream and the collapse to bf16; the kernel computes them in fp32 and the norm with
`rsqrt.approx` over BigFuse's sum-of-squares order. Up to two roundings (the collapse, the output) can each move an
element by one bf16 ulp, at most 2^-7 of the row's largest: 4 units of 2^-8 per element. Such roundings are rare: the
old stack measured at most 2e-3 of the elements differing from the engine's fused boundary (a reordered sum of squares),
gated here as the share differing from float64; at that share the relative RMS stays under 0.1 unit.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../..", "."]  # _v41_util; _validating; _hc_state
from _hc_state import EPS, boundary_state, gate_layer_input  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_lagged_layer_input import (  # noqa: E402,E501
    hc_lagged_layer_input,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


@pytest.mark.parametrize(
    "cell", hc_lagged_layer_input.CELLS, ids=[c.why[:56] for c in hc_lagged_layer_input.CELLS]
)
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_lagged_layer_input)
    s, gen = cell.spec, gen_for(cell)
    args = (*boundary_state(s["n"], s["d"], gen), EPS)
    flags = (s.get("pdl", False), s.get("trigger_first", False))
    got = hc_lagged_layer_input(*args, *flags)
    gate_layer_input(got, hc_lagged_layer_input.reference(*args, *flags))
