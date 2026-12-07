# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's resolved-stream boundary (`ops/residual/hc_pre_norm`) against its float64 reference.

Band: the layer input as K1's (`test_modeling_v2_hc_lagged_layer_input`): two bf16 roundings (the collapse, the
output) of fp32 arithmetic, 4 units of 2^-8 of the row's largest per element, at most 2e-3 of the elements (old-stack
measured share against the engine's boundary), relative RMS under 0.1 unit.
"""

import pytest
import torch

__extra_import_path__ = [
    "../../..",
    "../../../../..",
    ".",
]  # _v41_util; _validating; _hc_state
from _hc_state import EPS, boundary_state, gate_layer_input  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_pre_norm import (  # noqa: E402,E501
    hc_pre_norm,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


@pytest.mark.parametrize("cell", hc_pre_norm.CELLS, ids=[c.why[:56] for c in hc_pre_norm.CELLS])
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_pre_norm)
    s, gen = cell.spec, gen_for(cell)
    _, r, _, _, pre, w = boundary_state(s["n"], s["d"], gen)
    gate_layer_input(hc_pre_norm(r, pre, w, EPS), hc_pre_norm.reference(r, pre, w, EPS))
