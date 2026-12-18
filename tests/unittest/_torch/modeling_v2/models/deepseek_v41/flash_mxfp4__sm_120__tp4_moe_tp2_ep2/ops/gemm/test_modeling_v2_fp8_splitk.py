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
from _v41_util import DEV, e4m3_weight, gen_for, spread_rows  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    # before the target import, which loads the sm_120 native library
    pytest.skip("sm_120 (RTX PRO 6000): the target's split-K kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.fp8_splitk import (  # noqa: E501
        fp8_splitk_linear,
        fp8_splitk_linear_rmsnorm,
        fp8_splitk_wo_a,
        raw_block_scales,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)


def _weight(n, k, gen):
    """E4M3 `[n, k]` and its raw 32x32 scales, read back from the loader's per-row expansion."""
    w, row_scales = e4m3_weight(n, k, gen)
    return w, raw_block_scales(row_scales)


# Both ends of the UE8M0 range, each with a finite exact product: weight block (0, 0) at scale byte 0 (2^-127) holds
# only the code 128 at [0, 0], against an activation of 2^120 (out[0, 0] = 1); block (1, 1) at byte 254 (2^127) only
# the code 2 at [32, 32], against an activation of 0.5 (out[1, 32] = 2^127, though the dequantized weight 2 x 2^127
# overflows FP32). Weight rows 0 and 32 hold nothing else; column 32 of x is zero but in row 1, and row 0 reads
# nothing in block column 1. And the largest bf16 activation, 255 x 2^120 at [2, 64], quantizes to the code 256 at
# scale 2^120 (2^128, past FP32) against the code 0.5 at [96, 64], scale byte 127: out[2, 96] = 2^127 (the rest of
# row 2's block quantizes to 0, and column 64 of the weight is zero but in row 96). Every other output stays finite.
_EXTREME_OUT = (((0, 0), 1.0), ((1, 32), 2.0**127), ((2, 96), 2.0**127))


def _plant_extreme_scales(w, s32, x):
    w[:64, :64] = 0.0
    w[0], w[32] = 0.0, 0.0
    w[0, 0], w[32, 32] = 128.0, 2.0
    s32[0, 0], s32[1, 1] = 0, 254
    x[0, 0], x[0, 32:64], x[:, 32] = 2.0**120, 0.0, 0.0
    x[1, 32] = 0.5
    w[:, 64], w[96, 64], s32[3, 2] = 0.0, 0.5, 127
    x[2, 64] = torch.finfo(torch.bfloat16).max


@pytest.mark.parametrize(
    "cell", fp8_splitk_linear.CELLS, ids=[c.why[:48] for c in fp8_splitk_linear.CELLS]
)
def test_splitk_linear_cells(cell, certifying):  # noqa: F811
    """Two calls with different rows (a folded reduce leaves its counters at zero for the next call), each against
    the reference; the extreme cell then plants `_EXTREME_OUT` and checks those outputs of op and reference exactly
    (the band's RMS is not meaningful next to 2^127)."""
    certifying(fp8_splitk_linear)
    s, gen = cell.spec, gen_for(cell)
    w, s32 = _weight(s["n"], s["k"], gen)
    for _ in range(2):
        x = spread_rows(s["m"], s["k"], gen)
        got = fp8_splitk_linear(x, w, s32)
        assert got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
        assert_within_ulp(got, fp8_splitk_linear.reference(x, w, s32), element_ulp=2.0, rms_ulp=0.5)
    if s.get("extreme"):
        x = spread_rows(s["m"], s["k"], gen)
        _plant_extreme_scales(w, s32, x)
        got, ref = fp8_splitk_linear(x, w, s32), fp8_splitk_linear.reference(x, w, s32)
        assert bool(got.isfinite().all()) and bool(ref.isfinite().all())
        for (i, j), v in _EXTREME_OUT:
            assert got[i, j].item() == v and ref[i, j].item() == v


@pytest.mark.parametrize(
    "cell",
    fp8_splitk_linear_rmsnorm.CELLS,
    ids=[c.why[:48] for c in fp8_splitk_linear_rmsnorm.CELLS],
)
def test_splitk_linear_rmsnorm_cells(cell, certifying):  # noqa: F811
    certifying(fp8_splitk_linear_rmsnorm)
    m, gen = cell.spec["m"], gen_for(cell)
    w, s32 = _weight(1280, 5120, gen)
    x = spread_rows(m, 5120, gen)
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
    o = spread_rows(t, 2 * 4096, gen).view(t, 2, 4096)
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
        fp8_splitk_linear(spread_rows(9, 5120, gen), w, rows)
    # a grouped O-A whose groups (64 of 32 rows) are narrower than the tile it would take at 17 rows (64 columns)
    wo, s32 = _weight(2048, 4096, gen)
    with validating(fp8_splitk_wo_a), pytest.raises(AssertionError, match="straddle"):
        fp8_splitk_wo_a(spread_rows(17, 64 * 4096, gen).view(17, 64, 4096), wo, s32, 64)
