# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The replicated Engram WKV projection (`ops/gemm/mxfp8_ws_linear`: the warp-specialized MXFP8 GEMM at 2049..2112
rows, FlashInfer's elsewhere) against its reference on every cell.

Weights are random E4M3 bytes with 32x32 UE8M0 block scales, expanded per row (as the loader does) and swizzled for
FlashInfer, and read back every 32nd row for the warp-specialized GEMM; activations are rows whose RMS spans three
decades.

Band (`mxfp8_linear`'s, the same products): the reference quantizes the activation with the kernel's rule, so op and
reference differ in the FP32 accumulation order (far below a bf16 step) and the one rounding to bf16 it can tip: at
most one bf16 step of an element, 2 units of 2^-8 of the row's largest value, and under half a unit in relative RMS.
The old stack measured the warp-specialized GEMM within rel-L2 1e-3 of an FP64 reference and torch.equal FlashInfer's
CUTLASS arm.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.fp8_splitk import (  # noqa: E501
    raw_block_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
    mxfp8_weight_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_ws_linear import (  # noqa: E501
    mxfp8_ws_linear,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


@pytest.mark.parametrize(
    "cell", mxfp8_ws_linear.CELLS, ids=[c.why[:48] for c in mxfp8_ws_linear.CELLS]
)
def test_cells(cell, certifying):  # noqa: F811
    certifying(mxfp8_ws_linear)
    s, gen = cell.spec, gen_for(cell)
    m, n, k = s["m"], s["n"], s["k"]
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    rows = blocks.repeat_interleave(32, 0).contiguous()  # the loader's per-row expansion
    sw, s32 = mxfp8_weight_scales(rows), raw_block_scales(rows)
    rms = torch.logspace(-1.5, 1.5, m, device=DEV)[torch.randperm(m, generator=gen, device=DEV)]
    x = (torch.randn(m, k, generator=gen, device=DEV) * rms[:, None]).bfloat16()
    got = mxfp8_ws_linear(x, w, sw, s32)
    ref = mxfp8_ws_linear.reference(x, w, sw, s32)
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)
