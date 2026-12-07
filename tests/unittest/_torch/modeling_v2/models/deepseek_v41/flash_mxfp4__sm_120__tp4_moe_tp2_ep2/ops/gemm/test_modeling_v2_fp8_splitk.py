# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The split-K FP8 projections (`ops/gemm/fp8_splitk`: the plain GEMM, Q-A with its q_norm epilogue, the grouped
O-A) against their references on every cell.

Weights are random E4M3 bytes with raw 32x32 UE8M0 block scales (`raw_block_scales` of the loader's per-row
expansion); activations are rows whose RMS spans three decades.

Bands: the kernels quantize their activation exactly as the reference's `act_qdq` (the codes and scales bit for bit),
every product is exact, so the results differ in the FP32 summation order (split-K partials summed in index order) and
the one rounding to bf16 it can tip: 2 units of 2^-8 of the row's largest value per element, half a unit in relative
RMS (the `mxfp8_linear` band). The q_norm epilogue rounds the latent to bf16 and normalizes it with libdevice's rsqrt
where the reference's is exact: a latent element can sit one bf16 step apart, and the normalized row then one more
rounding step: the same 2-unit band.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.fp8_splitk import (  # noqa: E501
    fp8_splitk_linear,
    fp8_splitk_linear_rmsnorm,
    fp8_splitk_wo_a,
    raw_block_scales,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000): the target's split-K kernels",
)


def _weight(n, k, gen):
    """E4M3 `[n, k]` and its raw 32x32 scales, read back from the loader's per-row expansion."""
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    return w, raw_block_scales(blocks.repeat_interleave(32, 0).contiguous())


def _rows(m, k, gen):
    rms = torch.logspace(-1.5, 1.5, m, device=DEV)[torch.randperm(m, generator=gen, device=DEV)]
    return (torch.randn(m, k, generator=gen, device=DEV) * rms[:, None]).bfloat16()


@pytest.mark.parametrize(
    "cell", fp8_splitk_linear.CELLS, ids=[c.why[:48] for c in fp8_splitk_linear.CELLS]
)
def test_splitk_linear_cells(cell, certifying):  # noqa: F811
    certifying(fp8_splitk_linear)
    s, gen = cell.spec, gen_for(cell)
    w, s32 = _weight(s["n"], s["k"], gen)
    x = _rows(s["m"], s["k"], gen)
    got = fp8_splitk_linear(x, w, s32)
    assert got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
    assert_within_ulp(got, fp8_splitk_linear.reference(x, w, s32), element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell",
    fp8_splitk_linear_rmsnorm.CELLS,
    ids=[c.why[:48] for c in fp8_splitk_linear_rmsnorm.CELLS],
)
def test_splitk_linear_rmsnorm_cells(cell, certifying):  # noqa: F811
    certifying(fp8_splitk_linear_rmsnorm)
    m, gen = cell.spec["m"], gen_for(cell)
    w, s32 = _weight(1280, 5120, gen)
    x = _rows(m, 5120, gen)
    norm = (1 + 0.1 * torch.randn(1280, generator=gen, device=DEV)).bfloat16()
    got = fp8_splitk_linear_rmsnorm(x, w, s32, norm, 1e-6)
    ref = fp8_splitk_linear_rmsnorm.reference(x, w, s32, norm, 1e-6)
    assert got.shape == (m, 1280) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", fp8_splitk_wo_a.CELLS, ids=[c.why[:48] for c in fp8_splitk_wo_a.CELLS]
)
def test_splitk_wo_a_cells(cell, certifying):  # noqa: F811
    certifying(fp8_splitk_wo_a)
    t, gen = cell.spec["t"], gen_for(cell)
    w, s32 = _weight(2 * 1024, 4096, gen)
    o = _rows(t, 2 * 4096, gen).view(t, 2, 4096)
    got = fp8_splitk_wo_a(o, w, s32, 2)
    assert got.shape == (t, 2048) and got.dtype == torch.bfloat16 and got.is_contiguous()
    assert_within_ulp(got, fp8_splitk_wo_a.reference(o, w, s32, 2), element_ulp=2.0, rms_ulp=0.5)


def test_splitk_linear_rejects_row_scales():
    """Per-row `[N, K/32]` scales would be read as 32x32 blocks (row `32 b` of the expansion for block `b`): a wrong
    product without an error."""
    gen = torch.Generator(device=DEV).manual_seed(0)
    w, _ = _weight(512, 5120, gen)
    rows = torch.full((512, 160), 127, dtype=torch.uint8, device=DEV)
    with validating(fp8_splitk_linear), pytest.raises(AssertionError, match="raw 32x32"):
        fp8_splitk_linear(_rows(9, 5120, gen), w, rows)
