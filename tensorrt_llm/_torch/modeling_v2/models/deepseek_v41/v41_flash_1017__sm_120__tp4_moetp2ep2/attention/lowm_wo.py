# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 decode output projection (O-A + O-B) on this ModelCore's low-M kernels.

The shared SM120 chain for the grouped 128x128-block FP8 ``o_a_proj`` is ``mla_rope_inplace``
(BF16 inverse RoPE), the 1x128 UE8M0 per-token quantization and the SM120 block-scaled BMM, then
``o_b_proj`` (``mxfp8_quantize`` + MXFP8 GEMM) and its row-parallel all-reduce. For decode steps
of 1 to ``MAX_ROWS`` rows ``LowMWOProjection`` runs two launches instead:

1. ``csa2_lowm_wo_a`` (``csrc/csa2LowMWo.cu``): the same inverse RoPE and 1x128 quantization fused
   with the grouped O-A GEMM, writing the O-LoRA latent ``[M, groups * rank]``. It stages its
   weights before ``griddepcontrol.wait`` and triggers its dependents at its start, so O-B's
   weight staging overlaps it.
2. ``csa2_mxfp8_low_m_gemm`` on O-B (in-kernel MXFP8 quantization, byte-equal to
   ``mxfp8_quantize``). The caller reduces its output across TP as ``o_b_proj`` would.

Measured per layer at the TP4 shapes on RTX PRO 6000: 35.4 -> 17.0 us. The GEMM products are
summed in another order than the shared chain's.
"""

from __future__ import annotations

import functools

import torch

from .. import native_ops

MAX_ROWS = 8
# (warps, cluster_k, row_tiles) per decode row count, from a 40-layer cold-L2 PDL graph chain sweep
# at the TP4 rank shapes (O-A [2 groups, 1024, 4096], O-B [5120, 2048]).
_WO_A_CONFIGS = {m: ((4, 2, 2) if m <= 2 else (8, 4, 2)) for m in range(1, MAX_ROWS + 1)}
_WO_B_CONFIGS = {m: ((4, 1, 1) if m <= 2 else (8, 1, 2)) for m in range(1, MAX_ROWS + 1)}


@functools.lru_cache(maxsize=None)
def available(device_index: int) -> bool:
    """Whether the low-M O-A and O-B ops serve this device (SM120 with the ops built)."""
    return (
        torch.cuda.get_device_capability(device_index) == (12, 0)
        and hasattr(native_ops, "csa2_lowm_wo_a")
        and hasattr(native_ops, "csa2_mxfp8_low_m_gemm")
    )


def ue8m0_block_scales(scale: torch.Tensor, rank: int, depth: int) -> torch.Tensor | None:
    """The UE8M0 bytes ``[groups, rank / 128, depth / 128]`` of the O-A 128x128 block scales, or
    None when ``scale`` holds anything else.

    ``scale`` is either the SM120 block-scaled BMM's layout (int32 ``[groups, rank, ceil(depth /
    512)]``: per row, four UE8M0 bytes per word, least significant first, rows of a 128-row block
    equal) or FP32 power-of-two scales ``[groups, rank / 128, depth / 128]``.
    """
    if rank % 128 or depth % 128 or scale.dim() != 3:
        return None
    groups, blocks = scale.shape[0], depth // 128
    if scale.dtype == torch.int32 and scale.shape[1:] == (rank, (blocks + 3) // 4):
        data = scale.contiguous().view(torch.uint8)[..., :blocks]
        data = data.reshape(groups, rank // 128, 128, blocks)
        first = data[:, :, :1]
        if not torch.equal(data, first.expand_as(data)):
            return None
        return first.squeeze(2).contiguous()
    if scale.dtype == torch.float32 and scale.shape[1:] == (rank // 128, blocks):
        exponent = torch.log2(scale)
        if not bool((exponent == exponent.round()).all()) or not bool(
            ((exponent >= -127) & (exponent <= 127)).all()
        ):
            return None
        return (exponent.round() + 127).to(torch.uint8).contiguous()
    return None


class LowMWOProjection:
    """O-A (inverse RoPE + 1x128 quantization fused) and O-B of a decode step on the low-M kernels.

    Holds the live parameters (``o_a_proj`` E4M3 ``[groups, rank, depth]``, the O-B MXFP8 weight
    and its 1-D swizzled UE8M0 scales) plus the O-A block scales re-encoded once as UE8M0 bytes.
    """

    def __init__(
        self,
        o_a_proj: torch.Tensor,
        o_a_scale_bytes: torch.Tensor,
        o_b_weight: torch.Tensor,
        o_b_scale: torch.Tensor,
        cos_sin: torch.Tensor,
        head_dim: int,
        nope_dim: int,
    ) -> None:
        self.o_a_proj = o_a_proj
        self.o_a_scale_bytes = o_a_scale_bytes
        self.o_b_weight = o_b_weight
        self.o_b_scale = o_b_scale
        self.cos_sin = cos_sin
        self.groups = o_a_proj.shape[0]
        self.head_dim = head_dim
        self.nope_dim = nope_dim

    def o_a(self, output: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """O-LoRA latent ``[M, groups * rank]`` BF16 of the attention output ``[M, heads * dim]``."""
        rows = output.shape[0]
        return native_ops.csa2_lowm_wo_a(
            output.view(rows, -1),
            positions.reshape(-1),
            self.cos_sin,
            self.o_a_proj,
            self.o_a_scale_bytes,
            self.groups,
            self.head_dim,
            self.nope_dim,
            *_WO_A_CONFIGS[rows],
            True,
        )

    def o_b(self, latent: torch.Tensor) -> torch.Tensor:
        """``mxfp8(latent) @ o_b_weight^T`` in BF16: this rank's partial O-B output."""
        cfg = _WO_B_CONFIGS[latent.shape[0]]
        return native_ops.csa2_mxfp8_low_m_gemm(
            latent, self.o_b_weight, self.o_b_scale, *cfg, 0, True
        )[0]

    def warm(self) -> None:
        """Launch every row count's configuration once, eagerly, before graph capture."""
        device = self.o_a_proj.device
        width = self.groups * self.o_a_proj.shape[2]
        for rows in range(1, MAX_ROWS + 1):
            output = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
            positions = torch.zeros((rows,), dtype=torch.int32, device=device)
            self.o_b(self.o_a(output, positions))
