# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 low-M MXFP8 GEMMs of the CSA2 decode input projections (``csrc/csa2LowMGemm.cu``).

``csa2_mxfp8_low_m_gemm`` is the SM120 port of the MiniMax-M3 low-M MXFP8 GEMM. Each CTA
bulk-copies its weight slice into shared memory before ``griddepcontrol.wait``, quantizes its
activation K slice in the kernel (byte-equal to ``trtllm::mxfp8_quantize(x, True)``) and runs
m16n8k32 E4M3 MMAs with a fixed-order warp and cluster (DSMEM) split-K reduction. At decode row
counts it replaces ``mxfp8_quantize`` plus a FlashInfer MXFP8 GEMM; the product is the same math
summed in another order.

``csa2_qnorm_low_m_gemm`` fuses the Q-A latent's RMSNorm, its MXFP8 quantization and the Q-B GEMM
(optionally Q-B and the index-Q projection over one concatenated weight) into one launch. It is
step B of the attention-input chain: step A (Q-A + KV over the fused weight) triggers its PDL
dependents at its start, so B stages its weights while A streams.

Only the (N, K) projections and row counts in the tables below were measured faster than the
quantize + GEMM pair; the caller keeps its path for everything else. Every configuration is
launched once eagerly (``warm``) before any CUDA graph is captured, so each kernel instance has
its shared-memory attributes set outside capture.
"""

from __future__ import annotations

import functools

import torch

from .. import native_ops

MAX_ROWS = 8

# (warps, cluster_k, row_tiles) per row count, for one TP4 rank's shapes on RTX PRO 6000 (188 SMs),
# from cold-L2 PDL CUDA-graph chains.
Config = tuple[int, int, int]

# Q-A || KV [1792, 5120] alone: 13.2 -> 10.5 us at M=1, 13.9 -> 10.6 at M=2, 14.0 -> 12.3 at M=4,
# 14.0 -> 13.4 at M=8 (quantize + FlashInfer GEMM -> this kernel).
_CONFIGS: dict[tuple[int, int], dict[int, Config]] = {
    (1792, 5120): {
        1: (8, 2, 2),
        2: (8, 2, 2),
        **{m: (8, 4, 1) for m in range(3, MAX_ROWS + 1)},
    },
}
# Q-A || KV when the fused q_norm + Q-B kernel follows it (the co-resident pair's best differs).
_CHAIN_A_CONFIGS: dict[tuple[int, int], dict[int, Config]] = {
    (1792, 5120): {
        1: (4, 4, 2),
        2: (8, 2, 2),
        **{m: (8, 4, 1) for m in range(3, MAX_ROWS + 1)},
    },
}
# Fused q_norm + quantization + Q-B (or Q-B || index-Q), K = q_lora_rank = 1280. Per layer of a
# 40-layer chain (Q-A + KV, then norm + quantize + GEMM -> the chain), us:
#   Q-B [8192, 1280]: 24.2 -> 19.5 (M=1), 22.7 -> 21.1 (2), 24.5 -> 21.5 (3), 24.6 -> 21.6 (4),
#                     24.7 -> 21.9 (5), 24.8 -> 24.1 (6), 25.8 -> 24.8 (7), 25.8 -> 24.9 (8);
#   Q-B || index-Q [12288, 1280]: 26.4 -> 24.0 (1), 28.2 -> 23.9 (2), 29.7 -> 27.0 (3),
#                     30.0 -> 27.0 (4); from M=5 within noise or slower, so absent.
_QNORM_CONFIGS: dict[tuple[int, int], dict[int, Config]] = {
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
# debug_flags bits of both ops: 1 triggers the PDL dependents at the kernel's start; 2 L2-prefetches
# the next kernel's weight and scale bytes (bits 3-4: where, bit 5: evict_last).
_TRIGGER_AT_START = 2
_L2_PREFETCH = 4
# Chain step A's L2 prefetch of step B's weights, per M: (position, evict_last, fraction / 256).
# Position 1 is after A's weights landed, 2 after A's PDL wait. At M=1 every B CTA is co-resident
# with A, so a prefetch only lengthens A; M >= 5 was not measured. A hint: outputs are unchanged.
# Per layer of the chain vs no prefetch: M=2 26.21 -> 25.48 us, M=4 27.49 -> 25.91 us.
_CHAIN_PREFETCH: dict[int, tuple[int, int, int]] = {2: (1, 0, 154), 3: (2, 0, 102), 4: (2, 0, 102)}


@functools.lru_cache(maxsize=None)
def available(device_index: int) -> bool:
    """Whether the low-M ops serve this device: an SM120 GPU and a library that carries them."""
    return (
        torch.cuda.get_device_capability(device_index) == (12, 0)
        and hasattr(native_ops, "csa2_mxfp8_low_m_gemm")
        and hasattr(native_ops, "csa2_qnorm_low_m_gemm")
    )


def gemm_config(n: int, k: int, rows: int, *, chain: bool = False) -> Config | None:
    """The configuration of an ``[rows, k] x [n, k]^T`` GEMM (``chain``: as step A), or None."""
    return (_CHAIN_A_CONFIGS if chain else _CONFIGS).get((n, k), {}).get(rows)


def qnorm_config(n: int, k: int, rows: int) -> Config | None:
    """The configuration of the fused q_norm + Q-B launch at ``rows`` rows, or None."""
    return _QNORM_CONFIGS.get((n, k), {}).get(rows)


def rows_aligned(x: torch.Tensor) -> bool:
    """Whether the kernels read ``x`` in place: unit column stride, 16-byte aligned rows."""
    return x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0


def mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    chain_next: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``mxfp8(x) @ weight^T`` in BF16 for BF16 ``x`` [M, K] and an MXFP8 ``weight`` [N, K] with
    its 1-D swizzled UE8M0 scales. Requires ``gemm_config(N, K, M, chain=chain_next is not None)``.

    ``chain_next`` = the (weight, scale) of the fused q_norm + Q-B launch the caller issues right
    after this one on the same stream: this launch then triggers its dependents at its start (that
    kernel reads nothing of this output before its PDL wait) and, where measured faster, prefetches
    those bytes into L2.
    """
    rows = x.shape[0]
    cfg = gemm_config(weight.shape[0], weight.shape[1], rows, chain=chain_next is not None)
    if chain_next is None:
        return native_ops.csa2_mxfp8_low_m_gemm(x, weight, weight_scale, *cfg, 0, True)[0]
    flags = _TRIGGER_AT_START
    prefetch = _CHAIN_PREFETCH.get(rows)
    if prefetch is None:
        return native_ops.csa2_mxfp8_low_m_gemm(
            x, weight, weight_scale, *cfg, 0, True, debug_flags=flags
        )[0]
    position, evict_last, fraction = prefetch
    flags |= _L2_PREFETCH | (position << 3) | (evict_last << 5)
    return native_ops.csa2_mxfp8_low_m_gemm(
        x,
        weight,
        weight_scale,
        *cfg,
        0,
        True,
        debug_flags=flags,
        pf_w=chain_next[0],
        pf_sf=chain_next[1],
        pf_frac=fraction,
    )[0]


def qnorm_mm(
    rows: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    n_split: int = 0,
) -> list[torch.Tensor]:
    """``qr = rmsnorm(rows)`` and ``mxfp8(qr) @ weight^T`` in one launch.

    ``rows`` is the raw Q-A latent [M, K] (``rows_aligned``). Returns ``[qr, out]``, or with
    ``n_split`` ``[qr, out[:, :n_split], out[:, n_split:]]``. Requires ``qnorm_config``.
    """
    cfg = qnorm_config(weight.shape[0], weight.shape[1], rows.shape[0])
    return native_ops.csa2_qnorm_low_m_gemm(
        rows, weight, weight_scale, norm_weight, eps, *cfg, n_split, True
    )


def warm(
    qkv: tuple[torch.Tensor, torch.Tensor],
    chain_targets: tuple[tuple[torch.Tensor, torch.Tensor, int], ...],
    norm_weight: torch.Tensor,
    eps: float,
) -> None:
    """Launch every configuration the decode path can pick, eagerly, before graph capture: Q-A + KV
    alone and as chain step A (with each prefetch target), and each chain step B
    (``chain_targets``: its weight, scale and ``n_split``)."""
    weight, scale = qkv
    n, k = weight.shape
    for rows in range(1, MAX_ROWS + 1):
        x = torch.zeros((rows, k), dtype=torch.bfloat16, device=weight.device)
        if gemm_config(n, k, rows) is not None:
            mm(x, weight, scale)
        for target, target_scale, n_split in chain_targets:
            if gemm_config(n, k, rows, chain=True) is None:
                continue
            if qnorm_config(target.shape[0], target.shape[1], rows) is None:
                continue
            latent = mm(x, weight, scale, chain_next=(target, target_scale))
            qnorm_mm(latent[:, : target.shape[1]], norm_weight, eps, target, target_scale, n_split)
