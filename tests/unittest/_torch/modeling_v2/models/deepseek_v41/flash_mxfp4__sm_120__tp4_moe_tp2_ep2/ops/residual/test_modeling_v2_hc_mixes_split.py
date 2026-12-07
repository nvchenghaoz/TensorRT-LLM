# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's boundary coefficients (`ops/residual/hc_mixes_split`) against the family's float64 reference.

Bands (old-stack measured against an fp32-accurate reference of the same stream; the float64 one is closer still):
pre / post rtol 1e-5, atol 1e-6; comb rtol 1e-4, atol 1e-5. The weight split is exact: its three parts add back to
`hc_fn` bit for bit (checked; the reference rebuilds `hc_fn` from them).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.residual.hc_mixes_split import (  # noqa: E402,E501
    hc_mixes_split,
    hc_mixes_weight,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)

EPS, ITERS = 1e-6, 20  # the checkpoint's rms_norm_eps and hc_eps; hc_sinkhorn_iters


@pytest.mark.parametrize(
    "cell", hc_mixes_split.CELLS, ids=[c.why[:56] for c in hc_mixes_split.CELLS]
)
def test_cells(cell, certifying):  # noqa: F811
    certifying(hc_mixes_split)
    s, gen = cell.spec, gen_for(cell)
    n, d = s["n"], s["d"]
    fn = torch.randn(24, 4 * d, generator=gen, device=DEV) / (4 * d) ** 0.5
    scale = torch.rand(3, generator=gen, device=DEV) + 0.5
    base = torch.randn(24, generator=gen, device=DEV) * 0.1
    r = torch.randn(n, 4, d, generator=gen, device=DEV).bfloat16()
    split = hc_mixes_weight(fn)
    assert torch.equal((split[0].float() + split[1].float() + split[2].float())[:, :24].t(), fn)
    args = (r, split, scale, base, EPS, ITERS, EPS, 2.0, s.get("pdl", False))
    pre, post, comb = hc_mixes_split(*args)
    rpre, rpost, rcomb = hc_mixes_split.reference(*args)
    torch.testing.assert_close(pre, rpre, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(post, rpost, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb, rcomb, rtol=1e-4, atol=1e-5)
