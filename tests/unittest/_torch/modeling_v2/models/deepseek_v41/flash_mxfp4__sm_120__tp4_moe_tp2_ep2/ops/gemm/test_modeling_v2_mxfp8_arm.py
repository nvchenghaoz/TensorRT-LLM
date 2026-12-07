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
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_arm import (  # noqa: E501
    mxfp8_act_quant,
    mxfp8_arm_gemm,
    mxfp8_rmsnorm_quant,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
    mxfp8_weight_scales,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000): the target's MXFP8 runners",
)


def _rows(m, k, gen):
    rms = torch.logspace(-1.5, 1.5, m, device=DEV)[torch.randperm(m, generator=gen, device=DEV)]
    return (torch.randn(m, k, generator=gen, device=DEV) * rms[:, None]).bfloat16()


def _bits_equal(a, b):
    assert a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "cell", mxfp8_act_quant.CELLS, ids=[c.why[:40] for c in mxfp8_act_quant.CELLS]
)
def test_act_quant_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_act_quant)
    x = _rows(cell.spec["m"], cell.spec["k"], gen_for(cell))
    got, ref = mxfp8_act_quant(x), mxfp8_act_quant.reference(x)
    _bits_equal(got[0], ref[0])
    _bits_equal(got[1], ref[1])


@pytest.mark.parametrize(
    "cell", mxfp8_rmsnorm_quant.CELLS, ids=[c.why[:40] for c in mxfp8_rmsnorm_quant.CELLS]
)
def test_rmsnorm_quant_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_rmsnorm_quant)
    m, gen = cell.spec["m"], gen_for(cell)
    x = _rows(m, 1280, gen)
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
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    sw = mxfp8_weight_scales(blocks.repeat_interleave(32, 0).contiguous())
    xq, xs = mxfp8_act_quant.reference(_rows(m, k, gen))
    got = mxfp8_arm_gemm(xq, xs, w, sw)
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    assert_within_ulp(got, mxfp8_arm_gemm.reference(xq, xs, w, sw), element_ulp=2.0, rms_ulp=0.5)
