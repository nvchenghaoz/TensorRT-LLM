# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 33..128-row projections' ops (`ops/gemm/mxfp8_arm`: the MXFP8 activation quantization, the q_norm that writes
it, FlashInfer's MXFP8 runner at a fixed tactic) against their references on every cell.

Bands:
* `mxfp8_act_quant`: bit for bit (codes and swizzled scale bytes, padding included).
* `mxfp8_rmsnorm_quant`: the normalized rows within one bf16 step per element (libdevice's rsqrt and a tree sum
  against an exact FP32 norm), half a unit in relative RMS; the codes and scales it writes are bit for bit the
  quantization of its own normalized rows (`mxfp8_act_quant.reference` of them): a step in a row moves its code, not
  the rule.
* `mxfp8_arm_gemm`: exact products of the dequantized operands summed in another FP32 order, one bf16 rounding: 2
  units of 2^-8 of the row's largest value per element, half a unit in relative RMS (the `mxfp8_linear` band).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, e4m3_weight, gen_for, spread_rows  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401


if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    # before the target import, which loads the sm_120 native library
    pytest.skip("sm_120 (RTX PRO 6000): the target's MXFP8 runners", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_arm import (  # noqa: E501
        mxfp8_act_quant,
        mxfp8_arm_gemm,
        mxfp8_rmsnorm_quant,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
        mxfp8_weight_scales,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)


def _bits_equal(a, b):
    assert a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "cell", mxfp8_act_quant.CELLS, ids=[c.why[:40] for c in mxfp8_act_quant.CELLS]
)
def test_act_quant_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_act_quant)
    x = spread_rows(cell.spec["m"], cell.spec["k"], gen_for(cell))
    got, ref = mxfp8_act_quant(x), mxfp8_act_quant.reference(x)
    _bits_equal(got[0], ref[0])
    _bits_equal(got[1], ref[1])


@pytest.mark.parametrize(
    "cell", mxfp8_rmsnorm_quant.CELLS, ids=[c.why[:40] for c in mxfp8_rmsnorm_quant.CELLS]
)
def test_rmsnorm_quant_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_rmsnorm_quant)
    m, gen = cell.spec["m"], gen_for(cell)
    x = spread_rows(m, 1280, gen)
    norm = (1 + 0.1 * torch.randn(1280, generator=gen, device=DEV)).bfloat16()
    qr, codes, scales = mxfp8_rmsnorm_quant(x, norm, 1e-6)
    ref = mxfp8_rmsnorm_quant.reference(x, norm, 1e-6)
    assert_within_ulp(qr, ref[0], element_ulp=1.0, rms_ulp=0.5)
    own_codes, own_scales = mxfp8_act_quant.reference(qr)
    _bits_equal(codes, own_codes)
    _bits_equal(scales, own_scales)


@pytest.mark.parametrize(
    "cell", mxfp8_arm_gemm.CELLS, ids=[c.why[:40] for c in mxfp8_arm_gemm.CELLS]
)
def test_arm_gemm_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_arm_gemm)
    s, gen = cell.spec, gen_for(cell)
    m, n, k = s["m"], s["n"], s["k"]
    w, row_scales = e4m3_weight(n, k, gen)
    sw = mxfp8_weight_scales(row_scales)
    xq, xs = mxfp8_act_quant.reference(spread_rows(m, k, gen))
    got = mxfp8_arm_gemm(xq, xs, w, sw)
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    assert_within_ulp(got, mxfp8_arm_gemm.reference(xq, xs, w, sw), element_ulp=2.0, rms_ulp=0.5)
    # a scale buffer one byte short of its padded grid is refused before a runner could read past it
    with validating(mxfp8_arm_gemm):
        for short in ((xs[:-1], sw), (xs, sw[:-1])):
            with pytest.raises(AssertionError, match="padded"):
                mxfp8_arm_gemm(xq, short[0], w, short[1])
