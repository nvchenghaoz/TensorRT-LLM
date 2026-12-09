# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the czie_moe_decode entry: the 9..128-row router (split-K GEMM + routing epilogue) and the persistent
routed experts on this rank's 192 experts and 1152-row intermediate slice, against the fp64 references.

Inputs as `_sm120_moe_inputs` draws them, the expert operands as `_Moe.post_load` views the stored experts (uint8
views and their TMA descriptors). Gates, on the rows without a near-tie (`clear_rows`, at least 90% of them):
* the router's: picked sets equal, weights within 1e-5 relative / 1e-6 absolute (as test_modeling_v2_dsv4_fused_router);
* every pick of the window has a sorted position, the others -1, and each row's pick rows sum (in fp64, unrounded)
  to within relative L2 1e-3 of the reference's -- the band the engine and the earlier sm_120
  implementation measured for this kernel against this reference (every product exact, fp32 accumulation in another
  order, the bf16 / E4M3 roundings at the same places).
The router's arrival word and the persistent kernel's control words are back at 0 after the launches.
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

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe import (  # noqa: E501
    czie_persist,
    czie_router,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.czie_moe_decode import (  # noqa: E501
    czie_moe_decode,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's ported decode MoE kernels",
)


def _per_token(pos, rows, t, d, k):
    """fp64 sum of each token's pick rows (no rounding: the gate compares the rows themselves)."""
    live = (pos >= 0).nonzero(as_tuple=True)[0]
    y = torch.zeros(t, d, dtype=torch.float64, device=DEV)
    return y.index_add_(0, live // k, rows[pos[live].long()].double())


@pytest.mark.parametrize(
    "cell", czie_moe_decode.CELLS, ids=[c.why[:44] for c in czie_moe_decode.CELLS]
)
def test_czie_moe_decode_cells(cell, certifying):  # noqa: F811
    certifying(czie_moe_decode)
    s = cell.spec
    gen = gen_for(cell)
    t, k, local, h, i = s["t"], s["top_k"], s["local"], s["hidden"], s["inter"]
    gw, gb = router(gen, s["experts"], h)
    w31, w31_sf, w2, w2_sf = experts(gen, local, i, h)
    w13u, s13u = (
        w31.view(torch.uint8).view(local, 2 * i, h // 2),
        w31_sf.view(torch.uint8).view(local, -1),
    )
    w2u, s2u = w2.view(torch.uint8).view(local, h, i // 2), w2_sf.view(torch.uint8).view(local, -1)
    descs = czie_persist.weight_descriptors(w13u, w2u)
    x = torch.randn(t, h, generator=gen, device=DEV).bfloat16()
    counter = torch.zeros(czie_router.COUNTER_WORDS, dtype=torch.int32, device=DEV)
    ctl = torch.zeros(czie_persist.control_words(local, i, t, k), dtype=torch.int32, device=DEV)
    args = (
        x,
        gw,
        gb,
        s["scale"],
        w13u,
        s13u,
        w2u,
        s2u,
        descs,
        s["limit"],
        s["slot_start"],
        counter,
        ctl,
    )
    weights, ids, pos, rows = czie_moe_decode(*args)
    rweights, rids, rpos, rrows = czie_moe_decode.reference(*args)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int64 and pos.dtype == torch.int32
    assert rows.dtype == torch.float32 and rows.shape == (t * k, h)
    clear = clear_rows(x, gw, gb, k)
    assert float(clear.float().mean()) >= 0.9, "too many near-tied rows: draw another seed"
    ok = clear & same_picks(ids, rids)
    assert bool(ok[clear].all()), "different experts picked"
    order, rorder = ids.argsort(-1), rids.argsort(-1)
    torch.testing.assert_close(
        weights.gather(1, order)[ok], rweights.gather(1, rorder)[ok], rtol=1e-5, atol=1e-6
    )
    rel = ids - s["slot_start"]
    assert torch.equal((pos >= 0).view(t, k), (rel >= 0) & (rel < local)), (
        "a local pick without a row"
    )
    y = _per_token(pos, rows, t, h, k)
    yref = _per_token(rpos, rrows, t, h, k)
    assert rel_l2(y[ok], yref[ok]) <= 1e-3, rel_l2(y[ok], yref[ok])
    torch.cuda.synchronize()
    assert not bool(counter.any()) and not bool(ctl.any()), "control words left set"
