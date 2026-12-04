# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/mhc/ar_pipeline: the prefill all-reduce -> lagged mHC boundary row-chunk pipeline.

* CPU: the chunk plan (served row range, aligned starts, no short last chunk);
* SM120: both stream roles (comm-stream all-reduces up to 6144 rows, swapped above) give the
  unpipelined TP-replicated ``mHC.fused_hc_lagged`` bitwise, with the all-reduce stood in by a
  per-chunk op that the unpipelined reference applies to the whole tensor.
"""

import importlib

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2"
_H = 5120
_EPS = 1e-6
_ITERS = 20

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the pipeline serves SM120's deterministic prefill boundary",
)


def _arp():
    return importlib.import_module(f"{_PKG}.ops.mhc.ar_pipeline")


@pytest.mark.parametrize("rows", [2048, 4095, 4096, 5000, 6144, 8192, 8193])
def test_plan(rows):
    arp = _arp()
    bounds = arp.plan(rows)
    if not arp.PIPELINE_MIN_ROWS <= rows <= arp.PIPELINE_MAX_ROWS:
        assert bounds is None
        return
    assert bounds is not None and len(bounds) == arp.k_for(rows)
    assert bounds[0][0] == 0 and bounds[-1][1] == rows
    for (a, b), (c, _) in zip(bounds, bounds[1:]):
        assert b == c and a % arp.ROW_ALIGN == 0
    assert all(b - a >= arp.MIN_CHUNK_ROWS for a, b in bounds)


def _mhc(g):
    hc = importlib.import_module("tensorrt_llm._torch.modules.mhc.hyper_connection")
    m = hc.mHC(4, _H, _ITERS, dtype=torch.float32, eps=_EPS, norm_eps=_EPS, sinkhorn_eps=_EPS,
               post_mult_value=2.0).cuda()
    with torch.no_grad():
        m.fn.copy_(torch.randn(m.fn.shape, generator=g, device="cuda") / (4 * _H) ** 0.5)
        m.scale.copy_(torch.rand(3, generator=g, device="cuda") + 0.5)
        m.base.copy_(torch.randn(24, generator=g, device="cuda") * 0.1)
    m.replicated = True
    return m


@_needs_sm120
@pytest.mark.parametrize("rows", [4096, 8192])
def test_pipelined_boundary_is_bitwise_unpipelined(rows):
    arp = _arp()
    g = torch.Generator(device="cuda").manual_seed(rows)
    m = _mhc(g)
    assert arp.boundary_applies(m)
    x = torch.randn((rows, _H), generator=g, device="cuda").to(torch.bfloat16)
    residual = torch.randn((rows, 4, _H), generator=g, device="cuda").to(torch.bfloat16)
    post = 2 * torch.rand((rows, 4, 1), generator=g, device="cuda")
    comb = torch.softmax(torch.randn((rows, 4, 4), generator=g, device="cuda"), -1)
    pre = torch.rand((rows, 4, 1), generator=g, device="cuda") + _EPS
    w = (1 + 0.1 * torch.randn(_H, generator=g, device="cuda")).to(torch.bfloat16)

    def reduce(t):  # a row-wise stand-in for the TP all-reduce
        return (t.float() * 2).to(torch.bfloat16)

    ref = m.fused_hc_lagged(reduce(x), residual, post, comb, pre, norm_weight=w, norm_eps=_EPS)
    pipe = arp.ArBoundaryPipeline()
    calls = []

    def chunk_reduce(t):
        calls.append(t.shape[0])
        return reduce(t)

    bounds = arp.plan(rows)
    out = pipe.run(chunk_reduce, m, x, residual, post, comb, pre, w, _EPS, bounds)
    torch.cuda.synchronize()
    assert calls == [b - a for a, b in bounds]
    assert len(out) == len(ref) == 5
    for got, want in zip(out, ref):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert torch.equal(got, want)
