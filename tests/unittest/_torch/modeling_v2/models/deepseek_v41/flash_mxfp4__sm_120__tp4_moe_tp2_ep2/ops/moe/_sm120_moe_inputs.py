# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the sm_120 target's MoE decode op tests, in the layouts the target loads.

* Routed experts: random packed E2M1 bytes with UE8M0 exponents in [120, 123), in `load_routed_experts`'s CUTLASS
  layout (w3 rows then w1 rows, scales 128x4-swizzled per expert, int64 / int32 views). The window puts the FC1
  outputs of unit-variance rows near a standard deviation of 4, so the SwiGLU limit of 10 clamps a few percent.
* Router: bf16 weights of standard deviation 0.02 and fp32 biases of 0.01 (the scale of the engine's checks), so the
  logits of unit-variance rows sit near 1.4.
* Near-ties: rows whose 6th and 7th biased fp64 scores lie within `TIE_GAP` may route differently on the kernel's
  fp32 logits (a few fp32 ulp of error); the tests compare the other rows.
"""

import torch

DEV = "cuda"
TIE_GAP = 1e-5
_EXP_LO, _EXP_HI = 120, 123


def experts(gen: torch.Generator, local: int, inter: int, hidden: int):
    """(w31 int64 [E, 2I, H/16], w31_sf int32 [E, 2I, H/128], w2 int64 [E, H, I/16], w2_sf int32 [E, H, I/128])."""

    def weights(rows, k):
        packed = torch.randint(
            0, 256, (local, rows, k // 2), dtype=torch.uint8, device=DEV, generator=gen
        )
        exps = torch.randint(
            _EXP_LO, _EXP_HI, (local, rows, k // 32), dtype=torch.uint8, device=DEV, generator=gen
        )
        swz = (
            torch.ops.trtllm.block_scale_interleave(exps.contiguous())
            .view(exps.shape)
            .view(torch.int32)
        )
        return packed.view(torch.int64), swz

    w31, w31_sf = weights(2 * inter, hidden)
    w2, w2_sf = weights(hidden, inter)
    return w31, w31_sf, w2, w2_sf


def router(gen: torch.Generator, num_experts: int, hidden: int):
    """(gate weight bf16 [E, H], selection bias fp32 [E])."""
    w = (torch.randn(num_experts, hidden, generator=gen, device=DEV) * 0.02).to(torch.bfloat16)
    bias = torch.randn(num_experts, generator=gen, device=DEV) * 0.01
    return w, bias


def clear_rows(
    x: torch.Tensor, gate_weight: torch.Tensor, bias: torch.Tensor, top_k: int
) -> torch.Tensor:
    """bool [n]: the rows whose top_k-th and (top_k + 1)-th biased fp64 scores are more than TIE_GAP apart."""
    scores = (
        torch.sqrt(torch.nn.functional.softplus(x.double() @ gate_weight.double().t()))
        + bias.double()
    )
    top = scores.topk(top_k + 1, dim=-1).values
    return (top[:, top_k - 1] - top[:, top_k]) > TIE_GAP


def same_picks(ids: torch.Tensor, ref_ids: torch.Tensor) -> torch.Tensor:
    """bool [n]: the rows that pick the same expert set."""
    return (ids.long().sort(-1).values == ref_ids.long().sort(-1).values).all(-1)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))
