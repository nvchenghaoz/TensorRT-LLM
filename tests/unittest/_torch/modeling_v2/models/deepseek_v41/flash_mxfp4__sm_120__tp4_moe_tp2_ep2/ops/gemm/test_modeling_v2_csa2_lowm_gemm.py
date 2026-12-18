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
from _v41_util import DEV, e4m3_weight, gen_for, spread_rows  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    # before the target import, which loads the sm_120 native library
    pytest.skip("sm_120 (RTX PRO 6000): the target's low-M kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.csa2_lowm_gemm import (  # noqa: E501
        csa2_lowm_gemm,
        csa2_lowm_qnorm_gemm,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.gemm.mxfp8_linear import (  # noqa: E501
        mxfp8_weight_scales,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)


def _weight(n, k, gen):
    """E4M3 `[n, k]` and its swizzled scales."""
    w, row_scales = e4m3_weight(n, k, gen)
    return w, mxfp8_weight_scales(row_scales)


@pytest.mark.parametrize(
    "cell", csa2_lowm_gemm.CELLS, ids=[c.why[:60] for c in csa2_lowm_gemm.CELLS]
)
def test_lowm_gemm_cells(cell, certifying):  # noqa: F811
    """Each cell against the reference. The 1-row O-B cell then plants the top accepted weight scale byte (231,
    2^104) with the code 2^-9 at [0, 0] against an activation of 2^32 and checks out[0, 0] = 2^127 exactly, in op and
    reference: the product is finite while the two scales' product (2^128) is not."""
    certifying(csa2_lowm_gemm)
    s, gen = cell.spec, gen_for(cell)
    w, rows = e4m3_weight(s["n"], s["k"], gen)
    x = spread_rows(s["m"], s["k"], gen)
    chain = (
        _weight(12288, 1280, gen) if s["chain"] else None
    )  # the next launch's weights (prefetched only)
    sw = mxfp8_weight_scales(rows)
    got = csa2_lowm_gemm(x, w, sw, chain)
    ref = csa2_lowm_gemm.reference(x, w, sw, chain)
    assert got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)
    if not s["chain"] and s["m"] == 1:
        w[0], rows[0, 0], x[0] = 0.0, 231, 0.0
        w[0, 0], x[0, 0] = 2.0**-9, 2.0**32
        sw = mxfp8_weight_scales(rows)
        got, ref = csa2_lowm_gemm(x, w, sw), csa2_lowm_gemm.reference(x, w, sw)
        assert got[0, 0].item() == 2.0**127 and ref[0, 0].item() == 2.0**127


@pytest.mark.parametrize(
    "cell", csa2_lowm_qnorm_gemm.CELLS, ids=[c.why[:60] for c in csa2_lowm_qnorm_gemm.CELLS]
)
def test_lowm_qnorm_gemm_cells(cell, certifying):  # noqa: F811
    certifying(csa2_lowm_qnorm_gemm)
    s, gen = cell.spec, gen_for(cell)
    m, n, n_split = s["m"], s["n"], s["n_split"]
    w, sw = _weight(n, 1280, gen)
    # the raw latent is a column slice of the Q-A || KV output, read in place as the chain reads it
    latent = spread_rows(m, 1792, gen)[:, :1280]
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
        csa2_lowm_gemm(spread_rows(2, 2048, gen), w, rows)
    # a scale byte past the range the kernel's arithmetic is exact in
    rows[0, 0] = 232
    with validating(csa2_lowm_gemm), pytest.raises(AssertionError, match="scale bytes"):
        csa2_lowm_gemm(spread_rows(2, 2048, gen), w, mxfp8_weight_scales(rows))
