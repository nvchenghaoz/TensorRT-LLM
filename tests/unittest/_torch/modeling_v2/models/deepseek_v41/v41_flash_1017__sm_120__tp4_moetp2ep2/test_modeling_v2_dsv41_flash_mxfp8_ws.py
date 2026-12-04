# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/linear/mxfp8_ws: the persistent warp-specialized MXFP8 GEMM that serves the prefill Engram WKV.

* the arm table (CPU): served M ranges per (N, K), nothing else;
* SM120: repeat bitwise, rel_l2 <= 1e-3 vs the exact-product reference, a strided ``out`` view written in place,
  bitwise the GEMM it replaces (``trtllm::flashinfer_mm_mxfp8`` on the Linear's own quantization), and
  ``api.engram_wkv_prefill`` declines outside its rows.
"""

import importlib

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.linear"  # noqa: E501
REL_L2_MAX = 1e-3  # accumulation order only; an occasional BF16 output rounding flip


def _mod(name):
    return importlib.import_module(f"{_PKG}.{name}")


_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="czie_mxfp8_ws_mm targets SM120",
)


def _weight(n, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 64).clamp(-448, 448).to(torch.float8_e4m3fn).to(dev)
    s32 = (
        torch.randint(118, 124, (n // 32, k // 32), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .to(dev)
    )
    return w, s32


def _act(m, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, k, generator=g) * torch.rand(m, 1, generator=g) * 3
    return x.to(torch.bfloat16).to(dev)


def _ref_linear(xq, xs_raw, w, s32):
    """FP64 sum of the exact products, one BF16 rounding (xs_raw: biased UE8M0 [M, K/32])."""
    m, k = xq.shape
    a = (xq.float().view(m, k // 32, 32) * torch.exp2(xs_raw.float() - 127)[..., None]).view(m, k)
    s = torch.exp2(s32.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (a.double() @ (w.float() * s).double().t()).to(torch.bfloat16)


def _rel_l2(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def test_mxfp8_ws_arm_table():
    ws = _mod("mxfp8_ws")
    for n, k in ((25600, 6144), (32768, 1280)):
        assert ws.arm(2048, n, k) is None and ws.arm(2113, n, k) is None
        assert ws.arm(2049, n, k) == ws.arm(2112, n, k) == ws.WS_CFG
    assert ws.arm(2048, 1280, 5120) == ws.WS_CFG  # wq_a / shared w1 rows start at 2048
    assert ws.arm(2079, 1792, 5120) is None  # TRT-LLM's fused wq_a||wkv: not measured, not served
    assert ws.arm(2079, 5120, 2048) is None  # wo_b loses
    assert ws.arm(128, 25600, 6144) is None  # decode rows never


@_needs_sm120
@pytest.mark.parametrize("n,k,m", [(25600, 6144, 2079), (1280, 5120, 2049), (1280, 5120, 2112)])
def test_mxfp8_ws_bitwise_linear_gemm(n, k, m):
    ws, w_mod = _mod("mxfp8_ws"), _mod("weights")
    if not ws.available():
        pytest.skip("library built without csrc/czieMxfp8Ws*")
    w, s32 = _weight(n, k, "cuda", n + k + 7)
    x = _act(m, k, "cuda", m)
    xq, xs = torch.ops.trtllm.mxfp8_quantize(x, True)  # the Linear's own quantization
    y = ws.mm(xq, xs, w, s32)
    assert torch.equal(y, ws.mm(xq, xs, w, s32))
    xs_raw = xs.view(torch.uint8).reshape(-1)[
        w_mod.swizzle_offsets(torch.arange(m, device="cuda"), k // 32)
    ]
    assert _rel_l2(y, _ref_linear(xq, xs_raw.view(m, k // 32), w, s32)) <= REL_L2_MAX
    out = torch.zeros(m, n + 128, dtype=torch.bfloat16, device="cuda")  # strided out view
    ws.mm(xq, xs, w, s32, out=out[:, :n])
    assert torch.equal(out[:, :n], y) and not out[:, n:].any()
    # The GEMM it replaces: FlashInfer's CUTLASS MXFP8 GEMM on the same codes and swizzled weight scales.
    w_swz = w_mod.swizzled_from_raw32(s32, n)
    ref = torch.ops.trtllm.flashinfer_mm_mxfp8(xq, xs, w, w_swz, torch.bfloat16)
    assert torch.equal(y, ref)


@_needs_sm120
def test_engram_wkv_prefill_gate():
    api, ws = _mod("api"), _mod("mxfp8_ws")
    n, k = 25600, 6144
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="cuda")

    class _Proj:
        weight = w

    for m in (2048, 2113, 128):  # outside the served rows: the caller's Linear runs
        assert api.engram_wkv_prefill(_Proj(), torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")) is None
    if ws.available():
        # Not an MXFP8 Linear: declines inside the rows too (cached on the module).
        proj = _Proj()
        assert api.engram_wkv_prefill(proj, torch.zeros(2079, k, dtype=torch.bfloat16, device="cuda")) is None
        assert getattr(proj, api._WS_WEIGHT_ATTR) is None
