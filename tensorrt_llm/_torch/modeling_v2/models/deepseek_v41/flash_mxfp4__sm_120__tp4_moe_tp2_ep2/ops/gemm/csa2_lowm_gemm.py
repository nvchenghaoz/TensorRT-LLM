# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention's dense projections at 1..8 rows on this ModelCore's low-M MXFP8 GEMMs (``csrc/csa2LowMGemm.cu``).

``csa2_lowm_gemm``: each CTA bulk-copies its weight slice into
shared memory before ``griddepcontrol.wait``, quantizes its activation K slice in the kernel (byte-equal to
``trtllm::mxfp8_quantize(x, True)``) and runs m16n8k32 E4M3 MMAs with a fixed-order warp and cluster (DSMEM) split-K
reduction. At decode row counts it replaces ``mxfp8_quantize`` plus a FlashInfer MXFP8 GEMM (whose smallest tile is 128
rows); the product is the same math summed in another order. It serves Q-A || KV (as step A of the attention-input
chain, ``chain_next`` given) and O-B.

``csa2_lowm_qnorm_gemm`` fuses the Q-A latent's RMSNorm, its MXFP8 quantization and the Q-B GEMM (optionally Q-B and
the index-Q projection over one concatenated weight, ``n_split``) into one launch: step B of the chain. Step A triggers
its PDL dependents at its start (and, at 2..4 rows, L2-prefetches step B's weights), so B stages its weights while A
streams.

Each op picks the kernel's (warps, cluster_k, row_tiles) from its table by (N, K) and the row count: the TP4 rank's
shapes, tuned on cold-L2 PDL CUDA-graph chains on RTX PRO 6000 (188 SMs).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_q_norm import (
    csa2_q_norm,
)

from ... import native_ops
from .mxfp8_linear import mxfp8_linear, unswizzle_sf

MAX_ROWS = 8

# Q-A || KV [1792, 5120] as chain step A (the co-resident pair's best): quantize + FlashInfer GEMM -> this kernel,
# 13.2 -> 10.5 us at M=1, 13.9 -> 10.6 at M=2, 14.0 -> 12.3 at M=4, 14.0 -> 13.4 at M=8 (alone).
_CHAIN_A: dict = {(1792, 5120): {1: (4, 4, 2), 2: (8, 2, 2), **{m: (8, 4, 1) for m in range(3, 9)}}}
# Step A's L2 prefetch of step B's weights, per M: (position, fraction / 256). Position 1 is after A's weights
# landed, 2 after A's PDL wait. At M=1 every B CTA is co-resident with A, so a prefetch only lengthens A; M >= 5 was
# not measured. Per layer of the chain vs no prefetch: M=2 26.21 -> 25.48 us, M=4 27.49 -> 25.91 us.
_CHAIN_PREFETCH: dict = {2: (1, 154), 3: (2, 102), 4: (2, 102)}
# O-B [5120, 2048] after the low-M O-A (40-layer cold-L2 PDL graph chain sweep).
_PLAIN: dict = {(5120, 2048): {m: ((4, 1, 1) if m <= 2 else (8, 1, 2)) for m in range(1, 9)}}
# Fused q_norm + quantization + Q-B (or Q-B || index-Q), K = q_lora_rank = 1280. Per layer of a 40-layer chain (Q-A
# + KV, then norm + quantize + GEMM -> the chain), us:
#   Q-B [8192, 1280]: 24.2 -> 19.5 (M=1), 22.7 -> 21.1 (2), 24.5 -> 21.5 (3), 24.6 -> 21.6 (4),
#                     24.7 -> 21.9 (5), 24.8 -> 24.1 (6), 25.8 -> 24.8 (7), 25.8 -> 24.9 (8);
#   Q-B || index-Q [12288, 1280]: 26.4 -> 24.0 (1), 28.2 -> 23.9 (2), 29.7 -> 27.0 (3),
#                     30.0 -> 27.0 (4); from M=5 within noise or slower, so absent.
_QNORM: dict = {
    (8192, 1280): {
        1: (4, 1, 2),
        2: (4, 1, 4),
        3: (8, 1, 4),
        4: (8, 1, 4),
        5: (8, 1, 4),
        6: (8, 1, 2),
        7: (8, 1, 2),
        8: (8, 1, 2),
    },
    (12288, 1280): {1: (4, 1, 2), 2: (8, 1, 2), 3: (4, 1, 1), 4: (4, 1, 1)},
}
# The fused Q-B || index-Q launch serves indexed layers up to this many rows (its table's rows).
QB_INDEX_MAX_ROWS = 4


# The weight scale bytes the native low-M kernels apply exactly (`csrc/csa2LowMGemm.cu`, `csa2LowMWo.cu`): per 32-k
# block a kernel scales the block's dot product d of E4M3 codes by the weight scale first, then fuses the activation
# scale into its FP32 accumulation. A nonzero d is a multiple of 2^-18 below 2^23 in magnitude, so d * 2^(e - 127)
# is an exact normal FP32 value for every weight byte e in [19, 231]; the one rounding is then the accumulation's.
SCALE_BYTES = (19, 231)


def assert_scale_range(row_scales: torch.Tensor) -> None:
    """The weight's UE8M0 scale bytes (row-major) lie in `SCALE_BYTES` (2^-108 .. 2^104; checkpoints sit near 2^-10)."""
    lo, hi = SCALE_BYTES
    if row_scales.numel():
        assert lo <= int(row_scales.min()) and int(row_scales.max()) <= hi, (
            f"weight scale bytes in [{lo}, {hi}]: the kernel's scale arithmetic is exact there"
        )


def _assert_operands(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
    assert weight_scale.dtype == torch.uint8 and weight_scale.dim() == 1, (
        "weight_scale is the 1-D swizzled buffer of `mxfp8_weight_scales`: [N, K/32] row scales would be read as "
        "swizzled ones"
    )
    assert x.dim() == 2 and 1 <= x.shape[0] <= MAX_ROWS, "x is [M, K] with 1 <= M <= 8"
    n, k = weight.shape
    assert weight_scale.numel() >= -(-n // 128) * 128 * (-(-(k // 32) // 4) * 4), (
        "weight_scale holds the padded swizzled bytes"
    )
    assert_scale_range(unswizzle_sf(weight_scale, n, k // 32))


class Csa2LowMGemm(OpWrapper):
    """`y = mxfp8(x) @ W.T`, bf16 `[M, N]`, M 1..8.

    `x` bf16 `[M, K]` (unit column stride, 16-byte aligned rows; a column slice is read in place), `weight` the
    checkpoint's E4M3 `[N, K]` (contiguous) with its swizzled UE8M0 scales `weight_scale` (`mxfp8_weight_scales`).
    `chain_next`: the (weight, swizzled scales) of the `csa2_lowm_qnorm_gemm` launch the caller issues right after
    this one on the same stream: this launch then triggers its dependents at its start (that kernel reads nothing of
    this output before its PDL wait) and, where measured faster, L2-prefetches those bytes. Launch timing only.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {m} row(s): Q-A || KV [1792, 5120] as chain step A"
            + (" with step B's L2 prefetch" if m in _CHAIN_PREFETCH else ""),
            spec=dict(m=m, n=1792, k=5120, chain=True),
        )
        for m in (1, 2, 4, 8)
    ) + tuple(
        Cell(
            why=f"tp4 decode, {m} row(s): O-B [5120, 2048] over the rank's two O-A groups",
            spec=dict(m=m, n=5120, k=2048, chain=False),
        )
        for m in (1, 3, 8)
    )
    note = """
    The kernel quantizes the activation byte-equal to `trtllm::mxfp8_quantize` (the rule `mxfp8_linear.reference`
    applies), so op and reference differ only in the order of the FP32 accumulation and the one rounding to bf16.
    Only the (N, K) and row counts of the tables run (the kernel instances built for them).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        chain_next: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        m = x.shape[0]
        key = tuple(weight.shape)
        if chain_next is None:
            return native_ops.csa2_mxfp8_low_m_gemm(x, weight, weight_scale, *_PLAIN[key][m], False)
        cfg = _CHAIN_A[key][m]
        prefetch = _CHAIN_PREFETCH.get(m)
        if prefetch is None:
            return native_ops.csa2_mxfp8_low_m_gemm(x, weight, weight_scale, *cfg, True)
        return native_ops.csa2_mxfp8_low_m_gemm(
            x, weight, weight_scale, *cfg, True, chain_next[0], chain_next[1], *prefetch
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        chain_next: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """`mxfp8_linear.reference` (the activation quantized by the kernel's rule, FP32 product, one bf16 rounding);
        `chain_next` changes only the launch."""
        return mxfp8_linear.reference(x, weight, weight_scale)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        chain_next: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        _assert_operands(x, weight, weight_scale)
        table = _PLAIN if chain_next is None else _CHAIN_A
        assert x.shape[0] in table.get(tuple(weight.shape), {}), (
            "a measured (N, K) and row count of the op's tables"
        )


class Csa2LowMQnormGemm(OpWrapper):
    """`qr = rmsnorm(x) * norm_weight` (bf16 `[M, K]`) and `mxfp8(qr) @ W.T` in one launch, M 1..8, K = 1280.

    `x` is the raw Q-A latent `[M, 1280]` (unit column stride, 16-byte aligned rows: a column slice of the Q-A || KV
    output is read in place). Returns `[qr, out [M, N]]`, or with `n_split > 0` `[qr, out[:, :n_split],
    out[:, n_split:]]` (Q-B and index-Q of one concatenated weight), each contiguous.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = tuple(
        Cell(
            why=f"tp4 decode, {m} row(s): q_norm + Q-B [8192, 1280] (the rank's 16 heads)",
            spec=dict(m=m, n=8192, n_split=0),
        )
        for m in (1, 2, 5, 8)
    ) + tuple(
        Cell(
            why=f"tp4 decode on an indexed layer, {m} row(s): q_norm + Q-B || index-Q [8192 + 4096, 1280]",
            spec=dict(m=m, n=12288, n_split=8192),
        )
        for m in (1, 2, 3, 4)
    )
    note = """
    The kernel normalizes bit for bit as FlashInfer's rmsnorm (rsqrt.approx); the reference normalizes in FP32 with
    an exact rsqrt, so `qr` differs at most by one bf16 rounding step in a few elements, and the products then by
    what such a step moves in one E4M3 code of a 1280-long dot product.
    """

    def __call__(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        n_split: int = 0,
    ) -> List[torch.Tensor]:
        cfg = _QNORM[tuple(weight.shape)][x.shape[0]]
        return native_ops.csa2_qnorm_low_m_gemm(
            x, weight, weight_scale, norm_weight, eps, *cfg, n_split
        )

    def reference(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        n_split: int = 0,
    ) -> List[torch.Tensor]:
        """FP32 RMSNorm rounded to bf16 (`csa2_q_norm.reference`), then `mxfp8_linear.reference` on it, split at
        `n_split`."""
        qr = csa2_q_norm.reference(x, norm_weight, eps)
        out = mxfp8_linear.reference(qr, weight, weight_scale)
        if n_split:
            return [qr, out[:, :n_split].contiguous(), out[:, n_split:].contiguous()]
        return [qr, out]

    def is_valid(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        n_split: int = 0,
    ) -> None:
        _assert_operands(x, weight, weight_scale)
        assert x.shape[0] in _QNORM.get(tuple(weight.shape), {}), (
            "a measured (N, K) and row count of the op's table"
        )


csa2_lowm_gemm = Csa2LowMGemm()
csa2_lowm_qnorm_gemm = Csa2LowMQnormGemm()
