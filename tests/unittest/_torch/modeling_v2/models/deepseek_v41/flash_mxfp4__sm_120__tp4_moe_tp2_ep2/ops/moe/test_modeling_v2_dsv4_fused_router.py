# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the dsv4_fused_router entry: the one-launch router GEMV + top-6 gate against its fp64 routing reference.

Gates: on rows without a near-tie (`_sm120_moe_inputs.clear_rows`) the picked expert sets are equal, and the weights
of the same experts agree within 1e-5 relative / 1e-6 absolute: the kernel's logits are fp32 sums of exact bf16
products (a few fp32 ulp from fp64), and the softplus / sqrt / normalisation add a few more; a wrong pick, a missing
scale or a lost bias is far outside (the engine's router checks use the same band). The arrival counter is back at 0
after every launch.
"""

import pytest
import torch

__extra_import_path__ = [
    ".",
    "../../..",
    "../../../../..",
]  # _sm120_moe_inputs; _v41_util; _validating
from _sm120_moe_inputs import DEV, clear_rows, router, same_picks  # noqa: E402
from _v41_util import gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.dsv4_fused_router import (  # noqa: E501
    dsv4_fused_router,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's native router kernel",
)


@pytest.mark.parametrize(
    "cell", dsv4_fused_router.CELLS, ids=[c.why[:44] for c in dsv4_fused_router.CELLS]
)
def test_dsv4_fused_router_cells(cell, certifying):  # noqa: F811
    certifying(dsv4_fused_router)
    s = cell.spec
    gen = gen_for(cell)
    w, bias = router(gen, s["experts"], s["hidden"])
    x = torch.randn(s["n"], s["hidden"], generator=gen, device=DEV).bfloat16()
    counter = torch.zeros(1, dtype=torch.int32, device=DEV)
    ids, weights = dsv4_fused_router(x, w, bias, counter, s["scale"])
    rids, rweights = dsv4_fused_router.reference(x, w, bias, counter, s["scale"])
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert ids.shape == weights.shape == (s["n"], s["top_k"])
    assert int(counter[0]) == 0, "the last CTA resets the arrival counter"
    clear = clear_rows(x, w, bias, s["top_k"])
    assert bool(clear.any()), "every row of the cell near-ties: draw another seed"
    assert bool(same_picks(ids, rids)[clear].all()), "different experts picked"
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    torch.testing.assert_close(
        weights.gather(1, order)[clear], rweights.gather(1, rorder)[clear], rtol=1e-5, atol=1e-6
    )
