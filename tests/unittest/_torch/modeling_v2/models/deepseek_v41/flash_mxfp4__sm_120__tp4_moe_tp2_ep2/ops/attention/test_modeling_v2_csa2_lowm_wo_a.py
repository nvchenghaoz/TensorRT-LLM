# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_lowm_wo_a` (inverse RoPE + MXFP8 quantization + grouped O-A in one launch) against its reference on every
cell: the rank's 16 heads of 512 into its two O-A groups of 1024 x 4096, the checkpoint's block-32 E4M3 weight with
per-row 1x32 UE8M0 scales.

Band: the kernel rotates with mla_rope_inplace's fma sequence, the reference in the complex form, both in FP32 and
rounded to bf16, so a rotated element can land on the neighbouring bf16 value; the activation is then quantized by
the same `mxfp8_quantize` rule on both sides, and such an element moves at most one E4M3 code of a 4096-long dot
product (well under one unit of 2^-8 of the row's largest output). With the FP32 accumulation order and the one
bf16 rounding: 2 units per element of the row's largest value, half a unit in relative RMS. The input is not
modified.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_lowm_wo_a import (  # noqa: E501
    csa2_lowm_wo_a,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000): the target's low-M kernels",
)
HEADS, HD, RD, GROUPS, RANK, POSITIONS = 16, 512, 64, 2, 1024, 8192


def _rope_table():
    """The engine's `[P, 64]` fp32 layout (32 cos, then 32 sin) of a geometric-frequency rotary table."""
    angles = torch.arange(POSITIONS, device=DEV).float()[:, None] * torch.exp2(
        -torch.arange(RD // 2, device=DEV).float() / 2
    )
    return torch.cat([angles.cos(), angles.sin()], dim=1).contiguous()


@pytest.mark.parametrize(
    "cell", csa2_lowm_wo_a.CELLS, ids=[c.why[:40] for c in csa2_lowm_wo_a.CELLS]
)
def test_lowm_wo_a_cells(cell, certifying):  # noqa: F811
    certifying(csa2_lowm_wo_a)
    m, gen = cell.spec["m"], gen_for(cell)
    width = HEADS * HD // GROUPS
    w = (torch.randn(GROUPS * RANK, width, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (GROUPS * RANK // 32, width // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    scale = blocks.repeat_interleave(32, 0).contiguous()  # the loader's per-row expansion
    rms = torch.logspace(-1, 1, m, device=DEV)
    o = (torch.randn(m, HEADS * HD, generator=gen, device=DEV) * rms[:, None]).bfloat16()
    pos = torch.randint(0, POSITIONS, (m,), generator=gen, device=DEV, dtype=torch.int32)
    cos_sin = _rope_table()
    before = o.clone()
    got = csa2_lowm_wo_a(o, pos, cos_sin, w, scale, GROUPS, HD, RD)
    ref = csa2_lowm_wo_a.reference(o, pos, cos_sin, w, scale, GROUPS, HD, RD)
    assert torch.equal(o, before), "the attention output is read, not rotated in place"
    assert got.shape == (m, GROUPS * RANK) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)
