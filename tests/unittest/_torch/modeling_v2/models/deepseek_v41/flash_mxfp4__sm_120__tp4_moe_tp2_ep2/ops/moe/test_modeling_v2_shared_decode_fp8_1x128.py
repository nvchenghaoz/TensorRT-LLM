# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the shared_decode_fp8_1x128 entry: this rank's shared-expert piece at 1..8 rows on three small Triton
launches, against the fp64 product of the dequantized weights and the quantized activations.

Weights as test_modeling_v2_shared_expert_fp8_1x128.py draws them (E4M3 codes of standard deviation 32 with per-row
1x128 power-of-two scales 2**[-12, -8), the 576-row piece zero-padded to 640), the activations bf16 of standard
deviation 2. The reference applies the kernel's own quantizations and roundings (1x128 E4M3 of x and of the bf16
activation, bf16 gate | up), so the two differ only in fp32 accumulation order: that moves a bf16 rounding of a gate /
up value by one ulp in rare elements, and through the activation's E4M3 step one term of a down-projection sum. Gate
(`assert_within_ulp`, derived, not yet measured on SM120): 8 bf16 ulp of the row's magnitude per element, 2 ulp of
relative RMS -- one ulp is the outputs' own rounding.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.shared_decode_fp8_1x128 import (  # noqa: E501
    shared_decode_fp8_1x128,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's shared-expert decode kernels",
)
_OP = shared_decode_fp8_1x128


def _proj(rows, k, gen, live_rows=None, live_cols=None):
    """E4M3 `[rows, k]` with per-row 1x128 fp32 scales `2**[-12, -8)`; rows / columns past `live_*` are zero."""
    w = (torch.randn(rows, k, generator=gen, device=DEV) * 32).clamp(-448, 448)
    if live_rows is not None:
        w[live_rows:] = 0
    if live_cols is not None:
        w[:, live_cols:] = 0
    exps = torch.randint(-12, -8, (rows, k // 128), generator=gen, device=DEV).float()
    return w.to(torch.float8_e4m3fn), torch.exp2(exps)


@pytest.mark.parametrize("cell", _OP.CELLS, ids=[c.why[:44] for c in _OP.CELLS])
def test_shared_decode_fp8_1x128_cells(cell, certifying):  # noqa: F811
    certifying(_OP)
    s = cell.spec
    gen = gen_for(cell)
    h, part, pp, n = s["hidden"], s["part"], s["part_p"], s["n"]
    gate, gs = _proj(pp, h, gen, live_rows=part)
    up, us = _proj(pp, h, gen, live_rows=part)
    w2, s2 = _proj(h, pp, gen, live_cols=part)
    w13, s13 = torch.cat([gate, up]), torch.cat([gs, us])
    x = (torch.randn(n, h, generator=gen, device=DEV) * 2).bfloat16()
    y = _OP(x, w13, s13, w2, s2, s["limit"])
    ref = _OP.reference(x, w13, s13, w2, s2, s["limit"])
    assert y.shape == ref.shape == (n, h) and y.dtype == torch.bfloat16
    assert_within_ulp(y, ref, element_ulp=8, rms_ulp=2)
