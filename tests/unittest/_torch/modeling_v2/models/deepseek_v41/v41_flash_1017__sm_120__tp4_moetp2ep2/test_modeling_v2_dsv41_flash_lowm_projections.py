# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM120 low-M decode projections of the attention against PyTorch references.

* ``low_m_gemm.mm`` (Q-A + KV, alone and as chain step A) and ``low_m_gemm.qnorm_mm`` (q_norm +
  Q-B, and Q-B || index-Q): the MXFP8 activation quantization of the input, then the exact
  product of the dequantized operands; the kernels sum in another order and round once to BF16.
* ``LowMWOProjection``: inverse RoPE in BF16 and the 1x128 UE8M0 quantization, the grouped O-A
  GEMM, then O-B on the latent's MXFP8 quantization.
* ``ue8m0_block_scales`` reads the SM120 block-scaled BMM's packed O-A scales back as bytes.
* ``small_n_gemv``: the BF16 product in FP32, rounded once.
* The fakes give the shapes of the real outputs.

Shapes are one TP4 rank's: Q-A || KV 1792x5120, Q-B 8192x1280, Q-B || index-Q 12288x1280, O-A
2 groups x 1024x4096, O-B 5120x2048, index head weights 32x5120.
"""

import pytest
import torch

REL_L2_MAX = 1e-2

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the ModelCore's low-M kernels are built and dispatched for SM120",
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-30)).item()


def _mx_dequant_activation(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """FP32 values of the E4M3 + UE8M0 quantization of ``x`` per ``block`` columns: scale
    ``2^ceil(log2(amax / 448))``, as ``mxfp8_quantize`` and the 1x128 O-A quantization take it."""
    m, k = x.shape
    xf = x.float().view(m, k // block, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).view(m, k)


def _mxfp8_weight(n: int, k: int, gen: torch.Generator):
    """E4M3 ``[n, k]``, its swizzled 1-D UE8M0 scales, and its FP32 dequantization."""
    weight = (torch.randn(n, k, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    raw = torch.randint(118, 124, (n, k // 32), device="cuda", dtype=torch.uint8, generator=gen)
    swizzled = torch.ops.trtllm.block_scale_interleave(raw).reshape(-1)
    dequant = weight.float() * torch.exp2(raw.float() - 127).repeat_interleave(32, 1)
    return weight, swizzled, dequant


def _modules():
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.attention import (  # noqa: E501
        low_m_gemm,
        lowm_wo,
    )

    return low_m_gemm, lowm_wo


@pytest.mark.parametrize("chain", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_low_m_mm_matches_reference(rows, chain):
    low_m_gemm, _ = _modules()
    gen = torch.Generator(device="cuda").manual_seed(rows)
    weight, scale, dequant = _mxfp8_weight(1792, 5120, gen)
    x = (torch.randn(rows, 5120, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    next_weight, next_scale, _ = _mxfp8_weight(8192, 1280, gen)
    out = low_m_gemm.mm(x, weight, scale, chain_next=(next_weight, next_scale) if chain else None)
    torch.cuda.synchronize()
    assert out.shape == (rows, 1792) and out.dtype == torch.bfloat16
    assert _rel_l2(out, _mx_dequant_activation(x) @ dequant.T) <= REL_L2_MAX


@pytest.mark.parametrize("n, n_split", [(8192, 0), (12288, 8192)])
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_qnorm_mm_matches_reference(rows, n, n_split):
    low_m_gemm, _ = _modules()
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + n)
    weight, scale, dequant = _mxfp8_weight(n, 1280, gen)
    # The raw latent is a column slice of the Q-A || KV output, as the chain reads it.
    combined = (torch.randn(rows, 1792, device="cuda", generator=gen) * 4).to(torch.bfloat16)
    latent = combined[:, :1280]
    norm_weight = (1 + 0.1 * torch.randn(1280, device="cuda", generator=gen)).to(torch.bfloat16)
    eps = 1e-6
    outs = low_m_gemm.qnorm_mm(latent, norm_weight, eps, weight, scale, n_split)
    torch.cuda.synchronize()
    xf = latent.float()
    qr_ref = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * norm_weight.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(outs[0], qr_ref, rtol=1e-2, atol=1e-2)
    out = torch.cat(outs[1:], dim=1)
    assert out.shape == (rows, n)
    if n_split:
        assert outs[1].shape == (rows, n_split)
    assert _rel_l2(out, _mx_dequant_activation(outs[0]) @ dequant.T) <= REL_L2_MAX


def _inverse_rope_reference(output, positions, cos_sin, heads, head_dim, rope_dim):
    """``mla_rope_inplace``'s inverse GPT-J rotation of each head's last ``rope_dim`` channels,
    rounded to BF16."""
    x = output.float().view(output.shape[0], heads, head_dim).clone()
    table = cos_sin.view(cos_sin.shape[0], 2, rope_dim // 2)[positions.long()]
    cos, sin = table[:, None, 0], table[:, None, 1]
    rope = x[..., head_dim - rope_dim :]
    x1, x2 = rope[..., 0::2].clone(), rope[..., 1::2].clone()
    rope[..., 0::2] = x1 * cos + x2 * sin
    rope[..., 1::2] = x2 * cos - x1 * sin
    return x.to(torch.bfloat16).view(output.shape)


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_lowm_wo_projection_matches_reference(rows):
    _, lowm_wo = _modules()
    gen = torch.Generator(device="cuda").manual_seed(100 + rows)
    groups, rank, depth, heads, head_dim, rope_dim = 2, 1024, 4096, 16, 512, 64
    o_a = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    exponents = torch.randint(
        118, 124, (groups, rank // 128, depth // 128), device="cuda", generator=gen
    ).to(torch.uint8)
    o_b, o_b_scale, o_b_dequant = _mxfp8_weight(5120, groups * rank, gen)
    positions_max = 4096
    angles = torch.arange(positions_max, device="cuda").float()[:, None] * torch.exp2(
        -torch.arange(rope_dim // 2, device="cuda").float() / 4
    )
    cos_sin = torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()
    wo = lowm_wo.LowMWOProjection(
        o_a, exponents, o_b, o_b_scale, cos_sin, head_dim, head_dim - rope_dim
    )
    output = (torch.randn(rows, heads * head_dim, device="cuda", generator=gen) * 2).to(
        torch.bfloat16
    )
    positions = torch.randint(0, positions_max, (rows,), device="cuda", generator=gen).int()
    before = output.clone()
    latent = wo.o_a(output, positions)
    projected = wo.o_b(latent)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, before, rtol=0, atol=0)

    rotated = _inverse_rope_reference(output, positions, cos_sin, heads, head_dim, rope_dim)
    activation = _mx_dequant_activation(rotated, block=128).view(rows, groups, depth)
    weight = o_a.float() * torch.exp2(exponents.float() - 127).repeat_interleave(
        128, 1
    ).repeat_interleave(128, 2)
    latent_ref = torch.einsum("mgk,grk->mgr", activation, weight).reshape(rows, groups * rank)
    assert latent.shape == (rows, groups * rank) and latent.dtype == torch.bfloat16
    assert _rel_l2(latent, latent_ref) <= REL_L2_MAX
    assert projected.shape == (rows, 5120)
    assert _rel_l2(projected, _mx_dequant_activation(latent) @ o_b_dequant.T) <= REL_L2_MAX


def test_ue8m0_block_scales_reads_the_sm120_bmm_layout():
    from tensorrt_llm.quantization.utils import fp8_utils

    _, lowm_wo = _modules()
    gen = torch.Generator(device="cuda").manual_seed(5)
    groups, rank, depth = 2, 1024, 4096
    exponents = torch.randint(
        100, 140, (groups, rank // 128, depth // 128), device="cuda", generator=gen
    )
    scales = torch.exp2(exponents.float() - 127)
    packed = fp8_utils.transform_sf_into_required_layout(
        scales, mn=rank, k=depth, recipe=(1, 128, 128), num_groups=groups, is_sfa=False
    )
    expected = exponents.to(torch.uint8)
    torch.testing.assert_close(lowm_wo.ue8m0_block_scales(packed, rank, depth), expected)
    torch.testing.assert_close(lowm_wo.ue8m0_block_scales(scales, rank, depth), expected)
    assert lowm_wo.ue8m0_block_scales(scales * 1.5, rank, depth) is None


@pytest.mark.parametrize("m, n", [(1, 32), (2, 32), (4, 128), (8, 32)])
def test_small_n_gemv_matches_matmul(m, n):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.ops import (  # noqa: E501
        small_n_gemv,
    )

    gen = torch.Generator(device="cuda").manual_seed(m * 1000 + n)
    x = torch.randn((m, 5120), generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn((n, 5120), generator=gen, device="cuda") / 64).to(torch.bfloat16)
    assert small_n_gemv.small_n_gemv_fits(x, w)
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(small_n_gemv.small_n_gemv(x, w), ref, rtol=1e-2, atol=1e-2)
    assert not small_n_gemv.small_n_gemv_fits(torch.cat((x,) * 9), w)  # 9+ rows keep cuBLAS


def test_fakes_match_the_real_output_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2 import (  # noqa: E501
        native_ops,
    )

    gen = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(2, 1280, device="cuda", generator=gen).to(torch.bfloat16)
    weight, scale, _ = _mxfp8_weight(12288, 1280, gen)
    norm = torch.ones(1280, device="cuda", dtype=torch.bfloat16)
    o = torch.randn(2, 8192, device="cuda", generator=gen).to(torch.bfloat16)
    positions = torch.zeros(2, device="cuda", dtype=torch.int32)
    cos_sin = torch.ones(16, 2, 32, device="cuda")
    o_a = torch.zeros(2, 1024, 4096, device="cuda").to(torch.float8_e4m3fn)
    o_a_scale = torch.full((2, 8, 32), 127, device="cuda", dtype=torch.uint8)

    def calls():
        return (
            native_ops.csa2_mxfp8_low_m_gemm(x, weight, scale, 4, 1, 2, 0, True),
            native_ops.csa2_mxfp8_low_m_gemm(x, weight, scale, 4, 1, 2, 8192, True),
            native_ops.csa2_qnorm_low_m_gemm(x, weight, scale, norm, 1e-6, 8, 1, 2, 8192, True),
            [
                native_ops.csa2_lowm_wo_a(
                    o, positions, cos_sin, o_a, o_a_scale, 2, 512, 448, 4, 2, 2, True
                )
            ],
        )

    real = calls()
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = calls()
    for real_outs, fake_outs in zip(real, fake):
        assert [t.shape for t in real_outs] == [t.shape for t in fake_outs]
        assert [t.dtype for t in real_outs] == [t.dtype for t in fake_outs]
