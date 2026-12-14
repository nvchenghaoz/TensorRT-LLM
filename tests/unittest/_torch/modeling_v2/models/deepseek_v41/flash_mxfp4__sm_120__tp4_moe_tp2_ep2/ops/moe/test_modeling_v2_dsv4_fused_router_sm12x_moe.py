# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the dsv4_fused_router_sm12x_moe entry: the router launch that also routes for the SM12x chain, then the
chain's persistent fc1 + fc2, against the fp64 routing and routed-expert references.

Inputs as `_sm120_moe_inputs` draws them. Gates: the router's (picked sets equal, weights within 1e-5 relative /
1e-6 absolute on rows without a near-tie, see test_modeling_v2_dsv4_fused_router.py) and the chain's (relative L2
below 3e-2, see test_modeling_v2_sm12x_w4a8_moe.py), on the rows whose picks match the reference's. The arrival word
and the kernels' control words are back at 0 after the launches.
"""

import pytest
import torch

__extra_import_path__ = [
    ".",
    "../../..",
    "../../../../..",
]  # _sm120_moe_inputs; _v41_util; _validating
from _sm120_moe_inputs import DEV, clear_rows, experts, rel_l2, router, same_picks  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.dsv4_fused_router_sm12x_moe import (  # noqa: E501
    dsv4_fused_router_sm12x_moe,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's native router and SM12x MoE kernels",
)

_OP = dsv4_fused_router_sm12x_moe


@pytest.mark.parametrize("cell", _OP.CELLS, ids=[c.why[:44] for c in _OP.CELLS])
def test_dsv4_fused_router_sm12x_moe_cells(cell, certifying):  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe.sm12x.chain import (  # noqa: E501
        make_workspaces,
    )

    certifying(_OP)
    s = cell.spec
    gen = gen_for(cell)
    n, k, local = s["n"], s["top_k"], s["local"]
    gw, gb = router(gen, s["experts"], s["hidden"])
    w31, w31_sf, w2, w2_sf = experts(gen, local, s["inter"], s["hidden"])
    x = torch.randn(n, s["hidden"], generator=gen, device=DEV).bfloat16()
    counter = torch.zeros(1, dtype=torch.int32, device=DEV)
    ws = make_workspaces(local, s["hidden"], k, DEV)
    args = (x, gw, gb, counter, s["scale"], w31, w31_sf, w2, w2_sf, s["limit"], s["slot_start"], ws["route"][n],
            ws["sync"], ws["split_scratch"], ws["split_counters"])  # fmt: skip
    ids, weights, y = _OP(*args)
    rids, rweights, ref = _OP.reference(*args)
    assert y.dtype == torch.bfloat16 and y.shape == (n, s["hidden"])
    clear = clear_rows(x, gw, gb, k)
    assert bool(clear.all()), "a row of the cell near-ties: draw another seed"
    assert bool(same_picks(ids, rids).all()), "different experts picked"
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    torch.testing.assert_close(
        weights.gather(1, order), rweights.gather(1, rorder), rtol=1e-5, atol=1e-6
    )
    assert rel_l2(y, ref) < 3e-2, rel_l2(y, ref)
    torch.cuda.synchronize()
    assert int(counter[0]) == 0, "the last CTA resets the arrival counter"
    assert not bool(ws["sync"].any()) and not bool(ws["split_counters"].any()), (
        "control words left set"
    )
