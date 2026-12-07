# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs and the layer-input gate of the sm_120 target's Hyper-Connection boundary tests (not a test module).

The layer-input gate: both sides round the stream and the collapse to bf16; the kernels compute them in fp32 and the
norm with `rsqrt.approx` over a reordered sum of squares. Up to two roundings (the collapse, the output) can each move
an element by one bf16 ulp, at most 2^-7 of the row's largest: 4 units of 2^-8 per element. Such roundings are rare:
the old stack measured at most 2e-3 of the elements differing from the engine's fused boundary (a reordered sum of
squares), gated here as the share differing from float64; at that share the relative RMS stays under 0.1 unit.
"""

import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV  # noqa: E402
from _validating import assert_within_ulp  # noqa: E402

EPS, ITERS = 1e-6, 20  # the checkpoint's rms_norm_eps and hc_eps; hc_sinkhorn_iters


def boundary_state(n: int, d: int, gen: torch.Generator):
    """A plausible boundary input: the previous sub-layer's output, the stream, its post / comb (a Sinkhorn of a
    softmax) / pre, the norm weight."""
    x = torch.randn(n, d, generator=gen, device=DEV).bfloat16()
    r = torch.randn(n, 4, d, generator=gen, device=DEV).bfloat16()
    post = 2 * torch.rand(n, 4, generator=gen, device=DEV)
    comb = torch.softmax(torch.randn(n, 4, 4, generator=gen, device=DEV), -1) + EPS
    comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    pre = torch.rand(n, 4, generator=gen, device=DEV) + EPS
    w = (1 + 0.1 * torch.randn(d, generator=gen, device=DEV)).bfloat16()
    return x, r, post, comb.contiguous(), pre, w


def gate_layer_input(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert_within_ulp(got.float(), ref.float(), element_ulp=4.0, rms_ulp=0.1, ulp=2**-8)
    assert float((got != ref).float().mean()) <= 2e-3, "1-ulp roundings stay rare"
