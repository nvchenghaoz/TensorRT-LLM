# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tail_moe_graph: the 128-row decoder-replay MoE window as a per-layer CUDA graph.

A stand-in layer runs the real lagged mHC boundary (TP-replicated, as served) and a stand-in MoE.
The first eligible window runs eagerly, the second captures and replays, later ones replay with
new inputs; every graphed result equals the eager window bitwise. A signature change runs eagerly.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2"
_H = 5120
_EPS = 1e-6

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the tail graph serves the SM120 ModelCore",
)


class _Layer:
    """What ``tail_moe_graph`` reads of a decoder layer."""

    def __init__(self, deferred: bool):
        hc = importlib.import_module("tensorrt_llm._torch.modules.mhc.hyper_connection")
        g = torch.Generator(device="cuda").manual_seed(7)
        m = hc.mHC(4, _H, 20, dtype=torch.float32, eps=_EPS, norm_eps=_EPS, sinkhorn_eps=_EPS,
                   post_mult_value=2.0).cuda()
        with torch.no_grad():
            m.fn.copy_(torch.randn(m.fn.shape, generator=g, device="cuda") / (4 * _H) ** 0.5)
            m.scale.copy_(torch.rand(3, generator=g, device="cuda") + 0.5)
            m.base.copy_(torch.randn(24, generator=g, device="cuda") * 0.1)
        m.replicated = True
        self.hc_ffn = m
        self.post_attention_layernorm = SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(_H, generator=g, device="cuda")).to(torch.bfloat16),
            variance_epsilon=_EPS,
        )
        self._w = (torch.randn(_H, _H, generator=g, device="cuda") / _H**0.5).to(torch.bfloat16)
        self._v41_defer_post_mapping = deferred
        self.mapping = SimpleNamespace(enable_attention_dp=False, rank=0)
        self.mlp = SimpleNamespace(gate=SimpleNamespace(is_hashed=False))
        self.layer_idx = 21

    def forward_MoE(self, hidden_states, **kwargs):
        return hidden_states @ self._w


def _inputs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = 128
    x = torch.randn((rows, _H), generator=g, device="cuda").to(torch.bfloat16)
    residual = torch.randn((rows, 4, _H), generator=g, device="cuda").to(torch.bfloat16)
    post = 2 * torch.rand((rows, 4, 1), generator=g, device="cuda")
    comb = torch.softmax(torch.randn((rows, 4, 4), generator=g, device="cuda"), -1)
    pre = torch.rand((rows, 4, 1), generator=g, device="cuda") + _EPS
    return x, residual, post, comb, pre


@_needs_sm120
@pytest.mark.parametrize("deferred", [True, False])
def test_graphed_window_is_bitwise_eager(deferred):
    tmg = importlib.import_module(f"{_PKG}.tail_moe_graph")
    tmg._disabled = False
    layer = _Layer(deferred)
    meta = SimpleNamespace(
        csa2_replay_query_rows=torch.arange(128, device="cuda"),
        is_cuda_graph=False,
        num_generations=0,
        all_rank_num_tokens=None,
    )
    x, *_ = _inputs(0)
    assert tmg.eligible(layer, x, meta, None, None)
    assert not tmg.eligible(layer, x[:64], meta, None, None)
    assert not tmg.eligible(layer, x, SimpleNamespace(**{**vars(meta), "num_generations": 1}), None,
                            None)

    for step in range(4):
        args = _inputs(step)
        want = tmg.moe_window(layer, *args, meta, None)
        got = tmg.run(layer, *args, meta, None)
        if step < tmg.WARM_CALLS:
            assert got is None
            continue
        assert got is not None and len(got) == (5 if deferred else 2)
        for a, b in zip(got, want):
            assert torch.equal(a, b)
    # Another input layout than the captured one: the caller runs the window eagerly.
    x, residual, post, comb, pre = _inputs(9)
    assert tmg.run(layer, x, residual, post, comb, pre.transpose(0, 1).contiguous().transpose(0, 1),
                   meta, None) is None
