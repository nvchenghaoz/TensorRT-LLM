# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`hc_boundary_rows` (one row chunk of a prefill boundary: post mapping, then pre-mapping at the whole boundary's
tactic, written into the full outputs) against the float64 composition of `hc_post_mapping.reference` and
`hc_pre_mapping.reference` on its rows.

Bands (the family's `hc_pre_mapping` test, the same kernels): the post-updated stream within 2 bf16 units per element
and 0.2 relative RMS of the float64 composition; the pre-mapping (the mixes `pre`, `post`, `comb` within atol 2e-6 +
rtol 1e-5 at the fp32 FMA tactic, the fallback without an autotuning pass, and the layer input within 3 units and 0.5
RMS) against `hc_pre_mapping.reference` of the kernel's own post-updated rows, as the family test feeds it: a bf16
step of the stream moves the mixes by more than their band. Rows outside the chunk are left as they were.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_boundary_rows import (  # noqa: E501
    hc_boundary_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (  # noqa: E402
    hc_pre_mapping,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)
HC, D, EPS, ITERS, POST_MULT = 4, 5120, 1e-6, 20, 2.0


@pytest.mark.parametrize(
    "cell", hc_boundary_rows.CELLS, ids=[c.why[:48] for c in hc_boundary_rows.CELLS]
)
@torch.no_grad()
def test_boundary_rows_cells(cell, certifying):  # noqa: F811
    certifying(hc_boundary_rows)
    gen = gen_for(cell)
    n, (a, b) = cell.spec["n"], cell.spec["rows"]
    res = torch.randn(n, HC, D, generator=gen, device=DEV).bfloat16()
    post_p = 2 * torch.rand(n, HC, generator=gen, device=DEV)
    comb_p = torch.softmax(torch.randn(n, HC, HC, generator=gen, device=DEV), dim=-1).contiguous()
    pre_mix = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    mix = (2 + HC) * HC
    fn = torch.randn(mix, HC * D, generator=gen, device=DEV) * (2.0 / (HC * D) ** 0.5)
    scale = torch.tensor([0.5, 0.5, 0.5], device=DEV)
    base = torch.randn(mix, generator=gen, device=DEV) * 0.1
    norm_w = (1 + 0.1 * torch.randn(D, generator=gen, device=DEV)).bfloat16()
    y = torch.randn(b - a, D, generator=gen, device=DEV).bfloat16()
    f32 = dict(dtype=torch.float32, device=DEV)
    out = (
        torch.zeros_like(res),
        torch.zeros(n, HC, **f32),
        torch.zeros(n, HC, **f32),
        torch.zeros(n, HC, HC, **f32),
        torch.zeros(n, D, dtype=torch.bfloat16, device=DEV),
    )
    args = (
        y,
        res,
        post_p,
        comb_p,
        pre_mix,
        fn,
        scale,
        base,
        norm_w,
        HC,
        ITERS,
        EPS,
        EPS,
        EPS,
        POST_MULT,
        (a, b),
    )
    got = hc_boundary_rows(*args, out)
    ref = hc_boundary_rows.reference(*args, out)
    res_cur, pre, post, comb, h = got
    r_res = ref[0]
    assert_within_ulp(res_cur, r_res, element_ulp=2.0, rms_ulp=0.2)
    # the pre-mapping half on the kernel's own stream rows
    r_pre, r_post, r_comb, r_h = hc_pre_mapping.reference(
        res_cur.contiguous(),
        pre_mix[a:b],
        fn,
        scale,
        base,
        norm_w,
        HC,
        ITERS,
        EPS,
        EPS,
        EPS,
        POST_MULT,
    )
    for g, r in ((pre, r_pre), (post, r_post), (comb, r_comb)):
        torch.testing.assert_close(g, r.float(), atol=2e-6, rtol=1e-5)
    assert_within_ulp(h, r_h, element_ulp=3.0, rms_ulp=0.5)
    keep = torch.ones(n, dtype=torch.bool, device=DEV)
    keep[a:b] = False
    assert all(not bool(t[keep].any()) for t in out), "only the chunk's rows are written"
