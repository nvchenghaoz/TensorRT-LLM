# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""attention/prefill_wo_quant: the SM120 prefill O-A input (inverse RoPE + 1x128 UE8M0 quant + permute in
one launch) and the direct BMM write, against the shared chain they replace (bitwise):
``mla_rope_inplace`` (inverse) -> ``per_token_quant_and_transform(need_permute102=True)`` ->
``fp8_block_scaling_bmm_out`` through a temporary.

Shapes as served at TP4: 16 heads of 512 (448 NoPE + 64 RoPE) in 2 groups, O-LoRA rank 1024.
"""

import importlib

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2"
_HEADS, _GROUPS, _HEAD_DIM, _NOPE, _ROPE, _RANK = 16, 2, 512, 448, 64, 1024

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the prefill O-A input kernel serves SM120",
)


def _pwq():
    return importlib.import_module(f"{_PKG}.attention.prefill_wo_quant")


def _cos_sin(max_pos, dev):
    inv = 1.0 / (10000 ** (torch.arange(0, _ROPE, 2, dtype=torch.float32) / _ROPE))
    ang = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.stack([ang.cos(), ang.sin()], dim=1).contiguous().to(dev)  # [P, 2, ROPE/2]


def _inputs(m, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    o = (torch.randn(m, _HEADS, _HEAD_DIM, generator=g) * 2).to(torch.bfloat16).to(dev)
    pos = torch.randint(0, 40000, (m,), generator=g, dtype=torch.int32).to(dev)
    return o, pos


def _shared_chain(o, pos, cos_sin):
    from tensorrt_llm.quantization.utils import fp8_utils

    x = o.clone()
    torch.ops.trtllm.mla_rope_inplace(
        x, pos.view(-1), cos_sin, _HEADS, _NOPE, _ROPE, True, False
    )
    return fp8_utils.per_token_quant_and_transform(
        x.view(x.shape[0], _GROUPS, -1), need_permute102=True
    )


@_needs_sm120
@pytest.mark.parametrize("m", [1, 7, 128, 2049])
def test_inv_rope_quant_permute102_is_bitwise_the_shared_chain(m):
    dev = torch.device("cuda")
    pwq = _pwq()
    o, pos = _inputs(m, dev)
    cos_sin = _cos_sin(40000, dev)
    assert pwq.supports(o, cos_sin, _GROUPS, _NOPE, _ROPE)
    before = o.clone()
    values, scales = pwq.inv_rope_quant_permute102(o, pos, cos_sin, _GROUPS, _NOPE, _ROPE)
    ref_values, ref_scales = _shared_chain(o, pos, cos_sin)
    assert torch.equal(o, before)  # the input is not rotated in place
    assert values.shape == ref_values.shape and scales.shape == ref_scales.shape
    assert scales.stride() == ref_scales.stride()
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scales, ref_scales)


@_needs_sm120
@pytest.mark.parametrize("m", [9, 2049])
def test_direct_bmm_write_is_bitwise_the_staged_write(m):
    dev = torch.device("cuda")
    pwq = _pwq()
    o, pos = _inputs(m, dev, seed=1)
    cos_sin = _cos_sin(40000, dev)
    g = torch.Generator(device="cpu").manual_seed(2)
    gw = _HEAD_DIM * _HEADS // _GROUPS
    w = (torch.randn(_GROUPS, _RANK, gw, generator=g) * 32).clamp(-448, 448)
    w = w.to(torch.float8_e4m3fn).to(dev)
    # Power-of-two 128x128 block scales, as the checkpoint's O-A stores them.
    w_scale = torch.exp2(
        torch.randint(-12, -6, (_GROUPS, _RANK // 128, gw // 128), generator=g).float()
    ).to(dev)
    values, scales = pwq.inv_rope_quant_permute102(o, pos, cos_sin, _GROUPS, _NOPE, _ROPE)

    o_lora = torch.empty((m, _GROUPS, _RANK), dtype=torch.bfloat16, device=dev)
    latent = o_lora.transpose(0, 1)
    assert pwq.bmm_out_direct_ok(latent)
    torch.ops.trtllm.fp8_block_scaling_bmm_out(values, w, scales, w_scale, latent)

    ref_values, ref_scales = _shared_chain(o, pos, cos_sin)
    staged = torch.empty((_GROUPS, m, _RANK), dtype=torch.bfloat16, device=dev)
    torch.ops.trtllm.fp8_block_scaling_bmm_out(ref_values, w, ref_scales, w_scale, staged)
    assert torch.equal(o_lora, staged.transpose(0, 1))


def test_bmm_out_direct_ok_rejects_unaligned_views():
    pwq = _pwq()
    base = torch.empty((5, 2, 1024), dtype=torch.bfloat16)
    assert pwq.bmm_out_direct_ok(base.transpose(0, 1))
    assert not pwq.bmm_out_direct_ok(base.transpose(0, 1).float())
    shifted = torch.empty(5 * 2 * 1024 + 1, dtype=torch.bfloat16)[1:].view(5, 2, 1024)
    assert not pwq.bmm_out_direct_ok(shifted.transpose(0, 1))  # base not 16-byte aligned
    assert not pwq.bmm_out_direct_ok(base.transpose(1, 2))  # last stride not 1
