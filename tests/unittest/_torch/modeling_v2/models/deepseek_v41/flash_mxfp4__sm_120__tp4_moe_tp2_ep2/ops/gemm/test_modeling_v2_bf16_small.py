# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The index head-weight projections at decode row counts (`ops/gemm/bf16_small`: the CUDA-core GEMV at 1..8 rows,
the split-K tensor-core GEMM at 9..16) against the FP32 product on every cell.

Band: both sum exact bf16 x bf16 products in FP32 in another order and round once to bf16: the rounding can tip by
one bf16 step, 2 units of 2^-8 of the row's largest value per element (with margin for the order), half a unit in
relative RMS.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.bf16_small import (  # noqa: E501
    bf16_small_n_gemv,
    bf16_splitk_linear,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000): the target's small-N kernels",
)


def _inputs(cell):
    gen = gen_for(cell)
    x = torch.randn(cell.spec["m"], 5120, generator=gen, device=DEV).bfloat16()
    w = (torch.randn(32, 5120, generator=gen, device=DEV) / 64).bfloat16()
    return x, w


@pytest.mark.parametrize(
    "cell", bf16_small_n_gemv.CELLS, ids=[c.why[:24] for c in bf16_small_n_gemv.CELLS]
)
def test_small_n_gemv_cells(cell, certifying):  # noqa: F811
    certifying(bf16_small_n_gemv)
    x, w = _inputs(cell)
    got = bf16_small_n_gemv(x, w)
    assert got.shape == (x.shape[0], 32) and got.dtype == torch.bfloat16
    assert_within_ulp(got, bf16_small_n_gemv.reference(x, w), element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", bf16_splitk_linear.CELLS, ids=[c.why[:24] for c in bf16_splitk_linear.CELLS]
)
def test_splitk_linear_cells(cell, certifying):  # noqa: F811
    certifying(bf16_splitk_linear)
    x, w = _inputs(cell)
    got = bf16_splitk_linear(x, w)
    assert got.shape == (x.shape[0], 32) and got.dtype == torch.bfloat16
    assert_within_ulp(got, bf16_splitk_linear.reference(x, w), element_ulp=2.0, rms_ulp=0.5)
