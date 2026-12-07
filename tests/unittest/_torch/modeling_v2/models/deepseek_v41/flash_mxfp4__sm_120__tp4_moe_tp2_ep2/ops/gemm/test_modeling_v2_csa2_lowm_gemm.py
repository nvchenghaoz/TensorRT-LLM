# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The low-M decode projections (`ops/gemm/csa2_lowm_gemm`: Q-A || KV and O-B, the fused q_norm + Q-B [|| index-Q])
against their references on every cell.

Weights are random E4M3 bytes with 32x32 UE8M0 block scales expanded per row (as the loader does) and swizzled by
`mxfp8_weight_scales`; activations are rows whose RMS spans three decades, so every row gets its own quantization
scales.

Bands: the kernels quantize their activation with `mxfp8_quantize`'s rule, the reference's (bit for bit), so the
products differ in the FP32 accumulation order and the one rounding to bf16 it can tip: at most one bf16 step of an
element, 2 units of 2^-8 of the row's largest value, well under half a unit in relative RMS (the `mxfp8_linear`
band). The fused q_norm normalizes with rsqrt.approx where the reference's rsqrt is exact: a normalized element can
round to the neighbouring bf16 value (1 unit), and through it move one E4M3 code of a 1280-long dot product (about a
third of a unit of the row's largest output), inside the same 2-unit product band.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.csa2_lowm_gemm import (  # noqa: E501
    csa2_lowm_gemm,
    csa2_lowm_qnorm_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
    mxfp8_weight_scales,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000): the target's low-M kernels",
)


def _weight(n, k, gen):
    """E4M3 `[n, k]` and its swizzled scales (32x32 UE8M0 blocks expanded per row)."""
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    return w, mxfp8_weight_scales(blocks.repeat_interleave(32, 0).contiguous())


def _rows(m, k, gen):
    rms = torch.logspace(-1.5, 1.5, m, device=DEV)[torch.randperm(m, generator=gen, device=DEV)]
    return (torch.randn(m, k, generator=gen, device=DEV) * rms[:, None]).bfloat16()


@pytest.mark.parametrize(
    "cell", csa2_lowm_gemm.CELLS, ids=[c.why[:60] for c in csa2_lowm_gemm.CELLS]
)
def test_lowm_gemm_cells(cell, certifying):  # noqa: F811
    certifying(csa2_lowm_gemm)
    s, gen = cell.spec, gen_for(cell)
    w, sw = _weight(s["n"], s["k"], gen)
    x = _rows(s["m"], s["k"], gen)
    chain = (
        _weight(12288, 1280, gen) if s["chain"] else None
    )  # the next launch's weights (prefetched only)
    got = csa2_lowm_gemm(x, w, sw, chain)
    ref = csa2_lowm_gemm.reference(x, w, sw, chain)
    assert got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", csa2_lowm_qnorm_gemm.CELLS, ids=[c.why[:60] for c in csa2_lowm_qnorm_gemm.CELLS]
)
def test_lowm_qnorm_gemm_cells(cell, certifying):  # noqa: F811
    certifying(csa2_lowm_qnorm_gemm)
    s, gen = cell.spec, gen_for(cell)
    m, n, n_split = s["m"], s["n"], s["n_split"]
    w, sw = _weight(n, 1280, gen)
    # the raw latent is a column slice of the Q-A || KV output, read in place as the chain reads it
    latent = _rows(m, 1792, gen)[:, :1280]
    norm = (1 + 0.1 * torch.randn(1280, generator=gen, device=DEV)).bfloat16()
    got = csa2_lowm_qnorm_gemm(latent, norm, 1e-6, w, sw, n_split)
    ref = csa2_lowm_qnorm_gemm.reference(latent, norm, 1e-6, w, sw, n_split)
    assert len(got) == len(ref) == (3 if n_split else 2)
    assert_within_ulp(got[0], ref[0], element_ulp=1.0, rms_ulp=0.5)
    for g, r in zip(got[1:], ref[1:]):
        assert g.shape == r.shape and g.is_contiguous()
        assert_within_ulp(g, r, element_ulp=2.0, rms_ulp=0.5)


def test_lowm_gemm_rejects_row_scales():
    """Per-row `[N, K/32]` scales have the swizzled buffer's byte count at these shapes, and the kernel reads them as
    swizzled: a wrong product without an error."""
    gen = torch.Generator(device=DEV).manual_seed(0)
    w, _ = _weight(5120, 2048, gen)
    rows = torch.full((5120, 64), 127, dtype=torch.uint8, device=DEV)
    with validating(csa2_lowm_gemm), pytest.raises(AssertionError, match="swizzled"):
        csa2_lowm_gemm(_rows(2, 2048, gen), w, rows)
