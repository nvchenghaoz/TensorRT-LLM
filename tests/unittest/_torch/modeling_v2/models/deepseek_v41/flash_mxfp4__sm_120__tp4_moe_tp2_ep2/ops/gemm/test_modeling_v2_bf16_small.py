# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The index head-weight projection at decode row counts (`ops/gemm/bf16_small.bf16_small_n_linear`: the CUDA-core GEMV
at 1..8 rows, the split-K tensor-core GEMM at 9..16, F.linear above) against the FP32 product on every cell.

Band: each kernel sums exact bf16 x bf16 products in FP32 in another order and rounds once to bf16: the rounding can
tip by one bf16 step, 2 units of 2^-8 of the row's largest value per element (with margin for the order), half a unit
in relative RMS.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401


if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    # before the target import, which loads the sm_120 native library
    pytest.skip("sm_120 (RTX PRO 6000): the target's small-N kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.bf16_small import (  # noqa: E501
        bf16_small_n_linear,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)


@pytest.mark.parametrize(
    "cell", bf16_small_n_linear.CELLS, ids=[c.why[:24] for c in bf16_small_n_linear.CELLS]
)
def test_small_n_linear_cells(cell, certifying):  # noqa: F811
    certifying(bf16_small_n_linear)
    gen = gen_for(cell)
    x = torch.randn(cell.spec["m"], 5120, generator=gen, device=DEV).bfloat16()
    w = (torch.randn(32, 5120, generator=gen, device=DEV) / 64).bfloat16()
    got = bf16_small_n_linear(x, w)
    assert got.shape == (x.shape[0], 32) and got.dtype == torch.bfloat16
    assert_within_ulp(got, bf16_small_n_linear.reference(x, w), element_ulp=2.0, rms_ulp=0.5)
