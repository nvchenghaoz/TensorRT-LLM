# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention's dense projections at 9..32 rows, the index-Q projection at 5..8 rows (behind the low-M q_norm + Q-B)
and the grouped O-A at 9..128 rows, on the Triton split-K FP8 GEMMs
(``kernels/linear/splitk.py``, ``wo_a_splitk.py``): the activation quantized per 1x32 block in the GEMM's prologue,
the native block-scaled MMA over the checkpoint's E4M3 weight and its 32x32 UE8M0 block scales, a fixed-order split-K
reduce (folded into the GEMM launch at <= 16 rows).

The weights' scales are the RAW 32x32 bytes `[N/32, K/32]` (one per block, the checkpoint's own; the loader's per-row
expansion read back every 32nd row, `raw_block_scales`).

Numerics: the activation is quantized with DeepSeek's `act_quant` rule (amax clamped to 1e-4, a power-of-two scale
rounded up, E4M3 round-to-nearest), the reference `act_qdq` bit for bit; the GEMM's products are exact, summed in FP32
in another order, rounded once to bf16.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_q_norm import (
    csa2_q_norm,
)

from ...kernels.linear import splitk as _sk
from ...kernels.linear import wo_a_splitk as _woa

_INV_FP8_MAX = 1.0 / 448.0


def raw_block_scales(row_scales: torch.Tensor) -> torch.Tensor:
    """A weight's per-row 1x32 UE8M0 scales `[N, K/32]`, expanded from 32x32 blocks by the loader -> its raw 32x32
    block scales `[N/32, K/32]` (every 32nd row). A setup helper: run once at load."""
    return row_scales[::32].contiguous()


def act_quant_ref(x: torch.Tensor) -> tuple:
    """`x` `[M, K]` quantized per 1x32 block with `act_quant`'s rule (amax clamped to 1e-4, scale
    `2**ceil(log2(amax * fp32(1/448)))` from the exponent bits, clamp +-448, E4M3 round-to-nearest-even), as the
    kernels quantize their activations (bit for bit): `(codes E4M3 [M, K], biased scale exponents int32 [M, K/32])`."""
    m, k = x.shape
    xf = x.float().reshape(m, k // 32, 32)
    amax = xf.abs().amax(-1).clamp_min(1e-4)
    bits = (amax * _INV_FP8_MAX).view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = torch.exp2(e.float() - 127.0).unsqueeze(-1)
    codes = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.reshape(m, k), e


def act_qdq(x: torch.Tensor) -> torch.Tensor:
    """FP64 `[M, K]`: `act_quant_ref(x)` dequantized (FP64: the largest bf16 rows quantize to the code 256 at scale
    2^120, whose value 2^128 overflows FP32)."""
    m, k = x.shape
    codes, e = act_quant_ref(x)
    s = torch.exp2(e.double() - 127.0).unsqueeze(-1)
    return (codes.double().reshape(m, k // 32, 32) * s).reshape(m, k)


def block_dequant(weight: torch.Tensor, scale32: torch.Tensor) -> torch.Tensor:
    """FP64 values of an E4M3 `[N, K]` weight with raw 32x32 UE8M0 scales `[N/32, K/32]` (FP64: a code times
    2^127 is finite, so no dequantized weight overflows before its product)."""
    s = torch.exp2(scale32.double() - 127.0)
    return weight.double() * s.repeat_interleave(32, 0).repeat_interleave(32, 1)


def _matmul(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """`a @ w.T` in FP64 (exact products of the dequantized operands, a sum far below a bf16 step)."""
    return a.double() @ w.double().t()


def _assert_weight(weight: torch.Tensor, scale32: torch.Tensor, k_in: int) -> None:
    """`k_in`: the activation's K (columns of a row of x, or of one group of o)."""
    n, k = weight.shape
    assert k == k_in, (
        "the activation and the weight share K: the kernel takes K from the activation and walks the weight rows"
    )
    assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous(), (
        "weight is a contiguous E4M3 [N, K]: the kernel reads it as dense rows"
    )
    assert weight.data_ptr() % 16 == 0, (
        "the weight starts on a 16-byte boundary: the pre-wait L2 bulk prefetch reads 16-byte aligned rows"
    )
    assert (
        scale32.dtype == torch.uint8
        and scale32.is_contiguous()
        and scale32.shape == (n // 32, k // 32)
    ), (
        "scale is the raw 32x32 block bytes [N/32, K/32] (`raw_block_scales`): per-row scales would be read as blocks"
    )
    assert _sk.supported(n, k), "N and K multiples of 128"


class Fp8SplitkLinear(OpWrapper):
    """`y = act_qdq(x) @ dequant(W).T`, bf16 `[M, N]`, M 1..32 (the Target sends 9..32, and 5..8 for index-Q).

    `x` bf16 `[M, K]` contiguous; `weight` the checkpoint's E4M3 `[N, K]` (contiguous) with its raw 32x32 UE8M0 block
    scales `scale` uint8 `[N/32, K/32]`.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode, 9 rows: KV [512, 5120] (folded split-K reduce)",
            spec=dict(m=9, n=512, k=5120),
        ),
        Cell(
            why="tp4 decode, 32 rows: KV [512, 5120] (no PDL at this tile)",
            spec=dict(m=32, n=512, k=5120),
        ),
        Cell(
            why="tp4 decode, 16 rows: Q-B of the rank's 16 heads [8192, 1280]",
            spec=dict(m=16, n=8192, k=1280),
        ),
        Cell(
            why="tp4 decode, 24 rows: Q-B [8192, 1280], two splits", spec=dict(m=24, n=8192, k=1280)
        ),
        Cell(
            why="tp4 decode, 6 rows: the replicated index Q-B [4096, 1280] (untuned tile; scale bytes 0 and 254)",
            spec=dict(m=6, n=4096, k=1280, extreme=True),
        ),
        Cell(
            why="tp4 decode, 20 rows: index Q-B [4096, 1280] (BM 32 tile)",
            spec=dict(m=20, n=4096, k=1280),
        ),
        Cell(
            why="tp4 decode, 12 rows: O-B [5120, 2048] over the rank's latent",
            spec=dict(m=12, n=5120, k=2048),
        ),
        Cell(why="tp4 decode, 32 rows: O-B [5120, 2048]", spec=dict(m=32, n=5120, k=2048)),
    )
    note = "Bands: the product sums exact terms in another FP32 order and rounds once to bf16."

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return _sk.linear_fp8_smallm(x, weight, scale)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """`act_qdq(x) @ block_dequant(weight, scale).T` in FP64, rounded to bf16."""
        return _matmul(act_qdq(x), block_dequant(weight, scale)).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous(), (
            "x is a contiguous bf16 [M, K]: the kernel reads it with row stride K"
        )
        assert 0 < x.shape[0] <= _sk.MAX_M, "at most 32 rows (BM 16 / 32 tiles)"
        _assert_weight(weight, scale, x.shape[1])


class Fp8SplitkLinearRmsnorm(OpWrapper):
    """`rmsnorm(bf16(act_qdq(x) @ dequant(W).T)) * norm_weight`, bf16 `[M, N]`, M 9..32: the Q-A projection with its
    split-K reduce and the q_norm in one epilogue launch. Arguments as `fp8_splitk_linear`, plus the norm's weight
    (bf16 `[N]`) and epsilon."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="tp4 decode, 9 rows: Q-A [1280, 5120] + q_norm", spec=dict(m=9)),
        Cell(why="tp4 decode, 16 rows: Q-A + q_norm", spec=dict(m=16)),
        Cell(why="tp4 decode, 32 rows: Q-A + q_norm (BM 32, 16 splits)", spec=dict(m=32)),
    )
    note = """
    The epilogue sums the partials in index order, rounds the latent to bf16 and normalizes it with libdevice's rsqrt;
    the reference normalizes the FP32 product's bf16 rounding with an exact rsqrt, so the latent can sit one bf16 step
    apart in an element whose sum rounds the other way, and the norm adds its own last-bit difference.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return _sk.linear_fp8_rmsnorm(x, weight, scale, norm_weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """The projection rounded to bf16, then an FP32 RMSNorm rounded to bf16 (`csa2_q_norm.reference`)."""
        y = _matmul(act_qdq(x), block_dequant(weight, scale)).to(torch.bfloat16)
        return csa2_q_norm.reference(y, norm_weight, eps)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> None:
        Fp8SplitkLinear.is_valid(self, x, weight, scale)
        assert _sk.config(x.shape[0], weight.shape[0], x.shape[1], x.device)[3] > 1, (
            "a call that splits K: the norm runs in the split-K reduce"
        )
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (weight.shape[0],)
        assert norm_weight.is_contiguous(), "the epilogue reads the norm weight as dense"


class Fp8SplitkWoA(OpWrapper):
    """The grouped O-A of 9..128 rows: `out[:, g*R:(g+1)*R] = act_qdq(o[:, g]) @ dequant(W_g).T`, bf16 `[T, G*R]`
    contiguous (O-B's input as is).

    `o` bf16 `[T, G, W]` contiguous (the attention output after its inverse RoPE, viewed per group); `weight` the
    checkpoint's E4M3 `[G*R, W]` with raw 32x32 block scales `scale` uint8 `[G*R/32, W/32]`; `groups` = G. At T <= 32
    one launch quantizes `o` in its prologue; above, `o` is quantized once (`quant_act`) and the GEMM reads its codes.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {t} rows: O-A over the rank's 2 groups of 1024 x 4096 ({why})",
            spec=dict(t=t),
        )
        for t, why in (
            (9, "folded reduce"),
            (32, "BM 32, reduce launch"),
            (33, "quantized once, 8 splits"),
            (100, "quantized once, 4 splits"),
            (128, "the largest decode graph"),
        )
    )
    note = "As `fp8_splitk_linear`, per group."

    def __call__(
        self, o: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, groups: int
    ) -> torch.Tensor:
        return _woa.wo_a_splitk(o, weight, scale, groups)

    def reference(
        self, o: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, groups: int
    ) -> torch.Tensor:
        """Each group's `act_qdq(o[:, g]) @ block_dequant(W_g).T` in FP64, side by side, rounded to bf16."""
        t, g, width = o.shape
        w = block_dequant(weight, scale).view(groups, -1, width)
        return torch.cat([_matmul(act_qdq(o[:, i]), w[i]) for i in range(groups)], dim=1).to(
            torch.bfloat16
        )

    def is_valid(
        self, o: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, groups: int
    ) -> None:
        assert (
            o.dtype == torch.bfloat16
            and o.dim() == 3
            and o.is_contiguous()
            and o.shape[1] == groups
        ), (
            "o is a contiguous bf16 [T, G, W]: the kernel reads group g at column g * W of a row of G * W"
        )
        _assert_weight(weight, scale, o.shape[2])
        assert _woa.supported(o.shape[0], weight.shape[0], o.shape[2], groups), (
            "a grouped layout and row count the kernel tiles (tiles must not straddle groups)"
        )


fp8_splitk_linear = Fp8SplitkLinear()
fp8_splitk_linear_rmsnorm = Fp8SplitkLinearRmsnorm()
fp8_splitk_wo_a = Fp8SplitkWoA()
