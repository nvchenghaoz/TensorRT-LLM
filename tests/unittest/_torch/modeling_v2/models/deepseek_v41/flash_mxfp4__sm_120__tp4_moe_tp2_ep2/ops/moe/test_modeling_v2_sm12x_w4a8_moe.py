# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the sm12x_w4a8_moe entry: the SM12x MXFP8 x MXFP4 decode chain (route + q0, persistent fc1 + fc2) on this
rank's 192 experts and 1152-row intermediate slice, against its fp64 reference.

Weights as `_sm120_moe_inputs` draws them, in the layout the target loads (both sides read the same bytes); random
picks over all 384 experts, so about half fall outside the rank's window and must contribute nothing; random routing
weights. Gate: relative L2 error below 3e-2 -- the band the earlier sm_120 implementation's test measured for this same
chain and reference (the reference keeps the fc1 output and activation in fp32, and fc2 adds each pick's bf16 row with
atomics). The kernels' self-resetting words are back at 0 after the launch.
"""

import pytest
import torch

__extra_import_path__ = [
    ".",
    "../../..",
    "../../../../..",
]  # _sm120_moe_inputs; _v41_util; _validating
from _sm120_moe_inputs import DEV, experts, rel_l2  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.sm12x_w4a8_moe import (  # noqa: E501
    sm12x_w4a8_moe,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's SM12x MoE kernels",
)


@pytest.mark.parametrize(
    "cell", sm12x_w4a8_moe.CELLS, ids=[c.why[:44] for c in sm12x_w4a8_moe.CELLS]
)
def test_sm12x_w4a8_moe_cells(cell, certifying):  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe.sm12x.chain import (  # noqa: E501
        make_workspaces,
    )

    certifying(sm12x_w4a8_moe)
    s = cell.spec
    gen = gen_for(cell)
    n, k, local = s["n"], s["top_k"], s["local"]
    w31, w31_sf, w2, w2_sf = experts(gen, local, s["inter"], s["hidden"])
    x = torch.randn(n, s["hidden"], generator=gen, device=DEV).bfloat16()
    ids = torch.stack(
        [torch.randperm(s["experts"], generator=gen, device=DEV)[:k] for _ in range(n)]
    ).to(torch.int32)
    weights = torch.rand(n, k, generator=gen, device=DEV) + 0.1
    ws = make_workspaces(local, s["hidden"], k, DEV)
    args = (x, ids, weights, w31, w31_sf, w2, w2_sf, s["limit"], s["slot_start"], ws["route"][n], ws["sync"],
            ws["split_scratch"], ws["split_counters"])  # fmt: skip
    y = sm12x_w4a8_moe(*args)
    ref = sm12x_w4a8_moe.reference(*args)
    assert y.dtype == torch.bfloat16 and y.shape == (n, s["hidden"])
    rel = ids.long() - s["slot_start"]
    unrouted = ~((rel >= 0) & (rel < local)).any(-1)
    assert not bool(y[unrouted].any()), "a row without a pick in the window must be exactly zero"
    assert rel_l2(y, ref) < 3e-2, rel_l2(y, ref)
    torch.cuda.synchronize()
    assert not bool(ws["sync"].any()) and not bool(ws["split_counters"].any()), (
        "control words left set"
    )
