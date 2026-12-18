# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention's dense projections at 33..128 rows: the activation quantized once to MXFP8 (alone, or written by
the q_norm's own launch), then FlashInfer's `mm_mxfp8` runner of a fixed backend and tactic per shape
(``kernels/linear/mm_arms.py``).

Three ops, one per kernel: `mxfp8_act_quant` (Triton, `act_quant`'s rule, scales in the GEMM's swizzled layout),
`mxfp8_rmsnorm_quant` (Triton RMSNorm whose launch also writes the quantized activation) and `mxfp8_arm_gemm` (the
FlashInfer GEMM on those codes against the checkpoint's E4M3 weight and its swizzled 1x32 scales).
"""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_q_norm import (
    csa2_q_norm,
)

from ...kernels.linear import mm_arms as _arms
from ...kernels.linear.quant import quant_act
from ...kernels.linear.rmsnorm import rmsnorm_fp8_swz
from .fp8_splitk import act_quant_ref
from .mxfp8_linear import unswizzle_sf


def _swizzle_offsets(m: int, kb: int, device) -> torch.Tensor:
    """Flat offsets of the 128x4-swizzled scale entry of (row, 32-block) for `[m, kb]` (mm_mxfp8's layout)."""
    kbp = -(-kb // 4) * 4
    r = torch.arange(m, device=device).view(-1, 1)
    c = torch.arange(kb, device=device).view(1, -1)
    return (r // 128) * (kbp * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


def _codes_ref(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`act_quant`'s codes (E4M3 `[M, K]`) and its scale bytes swizzled, zero-padded (uint8 `[MP * KBP]`)."""
    m, k = x.shape
    kb = k // 32
    codes, e = act_quant_ref(x)
    mp, kbp = -(-m // 128) * 128, -(-kb // 4) * 4
    scales = torch.zeros(mp * kbp, dtype=torch.uint8, device=x.device)
    scales[_swizzle_offsets(m, kb, x.device).reshape(-1)] = e.to(torch.uint8).reshape(-1)
    return codes, scales


class Mxfp8ActQuant(OpWrapper):
    """`x` bf16 `[M, K]` -> `(codes E4M3 [M, K], scales uint8 [round_up(M, 128) * round_up(K/32, 4)])`: `act_quant`'s
    1x32 MXFP8 quantization, its scale bytes in mm_mxfp8's 128x4-swizzled layout (padding 0)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode, 33 rows: the attention input (hidden 5120) for Q-A and KV",
            spec=dict(m=33, k=5120),
        ),
        Cell(why="tp4 decode, 128 rows: the attention input", spec=dict(m=128, k=5120)),
        Cell(why="tp4 decode, 64 rows: the O-A latent (2048) for O-B", spec=dict(m=64, k=2048)),
    )
    note = "Bit for bit the reference (codes and scale bytes)."

    def __call__(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return quant_act(x, swizzle=True)

    def reference(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`act_quant_ref`'s codes and scale bytes, the bytes scattered into the swizzled layout."""
        return _codes_ref(x)

    def is_valid(self, x: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] % 32 == 0, (
            "bf16 [M, K] with whole 32-value blocks: a partial block is read past the row"
        )


class Mxfp8RmsnormQuant(OpWrapper):
    """`(qr, codes, scales)`: `qr = bf16(rmsnorm(x) * norm_weight)` `[M, D]` and `act_quant(qr)` as
    `mxfp8_act_quant` returns it, from one launch (the Q-A latent's q_norm feeding Q-B and index-Q)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="tp4 decode, 33 rows: q_norm of the Q-A latent (1280)", spec=dict(m=33)),
        Cell(why="tp4 decode, 128 rows: q_norm of the Q-A latent", spec=dict(m=128)),
    )
    note = """
    The kernel's rsqrt is libdevice's and its row sum a tree; the reference's exact, so `qr` can sit one bf16 step
    apart in a few elements. The codes and scales are bit for bit `mxfp8_act_quant.reference` of the kernel's own
    `qr`.
    """

    def __call__(
        self, x: torch.Tensor, norm_weight: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return rmsnorm_fp8_swz(x, norm_weight, eps)

    def reference(
        self, x: torch.Tensor, norm_weight: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """FP32 RMSNorm rounded to bf16 (`csa2_q_norm.reference`), then `mxfp8_act_quant.reference` of it."""
        qr = csa2_q_norm.reference(x, norm_weight, eps)
        return (qr, *_codes_ref(qr))

    def is_valid(self, x: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and x.shape[0] > 0
        d = x.shape[1]
        assert d % 32 == 0 and -(-(d // 32) // 4) * 4 * 32 <= 1 << (d - 1).bit_length(), (
            "whole 32-value blocks whose padded scale row fits the kernel's power-of-two row tile"
        )
        assert norm_weight.shape == (d,) and norm_weight.is_contiguous()


class Mxfp8ArmGemm(OpWrapper):
    """`y = dequant(xq, xs) @ dequant(W).T`, bf16 `[M, N]`, M 33..128: FlashInfer's `mm_mxfp8` runner at the fixed
    backend and tactic of `mm_arms.midm_arm(M, N, K)` (cuDNN or CUTLASS), resolved on the shape's first call, which is
    eager (the engine's warmup runs every decode batch size before it captures graphs); `trtllm::flashinfer_mm_mxfp8`
    on the same operands for a shape no arm can run with the installed FlashInfer (decided on that same first call, so
    a captured graph runs what the eager calls run).

    `xq` E4M3 `[M, K]` with its swizzled UE8M0 scales `xs` (`mxfp8_act_quant`); `weight` the checkpoint's E4M3
    `[N, K]` (contiguous) with its swizzled scales `weight_scale` (`mxfp8_weight_scales`).
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode, 128 rows: Q-A [1280, 5120] (cuDNN arm)",
            spec=dict(m=128, n=1280, k=5120),
        ),
        Cell(why="tp4 decode, 64 rows: Q-A (CUTLASS tactic 0)", spec=dict(m=64, n=1280, k=5120)),
        Cell(
            why="tp4 decode, 128 rows: KV [512, 5120] (cuDNN arm)", spec=dict(m=128, n=512, k=5120)
        ),
        Cell(
            why="tp4 decode, 48 rows: KV (CUTLASS default tactic)", spec=dict(m=48, n=512, k=5120)
        ),
        Cell(
            why="tp4 decode, 128 rows: Q-B [8192, 1280] (cuDNN default plan)",
            spec=dict(m=128, n=8192, k=1280),
        ),
        Cell(
            why="tp4 decode, 96 rows: index Q-B [4096, 1280] (CUTLASS tactic 1)",
            spec=dict(m=96, n=4096, k=1280),
        ),
        Cell(
            why="tp4 decode, 128 rows: O-B [5120, 2048] (CUTLASS tactic 2)",
            spec=dict(m=128, n=5120, k=2048),
        ),
    )
    note = "Exact products of the dequantized operands, summed in FP32 in the arm's order, rounded once to bf16."

    def __call__(
        self, xq: torch.Tensor, xs: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        out = _arms.mm(xq, xs, weight, weight_scale)
        if out is None:
            out = torch.ops.trtllm.flashinfer_mm_mxfp8(xq, xs, weight, weight_scale, torch.bfloat16)
        return out

    def reference(
        self, xq: torch.Tensor, xs: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """Both operands dequantized (their swizzled scales read back) and multiplied in FP64 (no scaled operand
        overflows before its product), rounded to bf16."""
        m, k = xq.shape
        n = weight.shape[0]
        a = xq.double() * torch.exp2(unswizzle_sf(xs, m, k // 32).double() - 127).repeat_interleave(
            32, 1
        )
        w = weight.double() * torch.exp2(
            unswizzle_sf(weight_scale, n, k // 32).double() - 127
        ).repeat_interleave(32, 1)
        return (a @ w.t()).to(torch.bfloat16)

    def is_valid(
        self, xq: torch.Tensor, xs: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> None:
        assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous(), (
            "the GEMM reads the weight as dense [N, K] rows"
        )
        assert xq.dtype == torch.float8_e4m3fn and xq.is_contiguous(), (
            "the codes are dense [M, K] rows"
        )
        assert xs.dim() == 1 and weight_scale.dim() == 1, (
            "both scales are the 1-D swizzled buffers: row-major bytes would be read as swizzled"
        )
        (m, k), n = xq.shape, weight.shape[0]
        assert weight.dim() == 2 and weight.shape[1] == k and k % 32 == 0, (
            "the codes and the weight share K"
        )
        kb = -(-(k // 32) // 4) * 4
        for scale, rows, what in ((xs, m, "xs"), (weight_scale, n, "weight_scale")):
            assert scale.dtype == torch.uint8 and scale.is_contiguous(), (
                f"{what} is contiguous UE8M0 bytes"
            )
            assert scale.numel() >= -(-rows // 128) * 128 * kb, (
                f"{what} holds the 128x4-swizzled bytes of its padded [rows, K/32] grid"
            )


mxfp8_act_quant = Mxfp8ActQuant()
mxfp8_rmsnorm_quant = Mxfp8RmsnormQuant()
mxfp8_arm_gemm = Mxfp8ArmGemm()
