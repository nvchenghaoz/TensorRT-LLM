# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Rotary table of integer positions, exact far beyond float32 range, and its rotation."""

from __future__ import annotations

import torch
from torch import Tensor

from ..runtime import ops

from .geometry_cache import GeometryCache, tensor_key


def rope_frequencies(*, dim: int, effective_dim: int, base: int) -> Tensor:
    """Float32 CPU frequencies ``[dim // 2]``: ``effective_dim // 2`` rotating pairs, then zeros.

    A zero frequency leaves its channel pair unrotated, so only ``effective_dim`` of the ``dim``
    channels rotate.
    """
    if effective_dim % 2 or not 0 < effective_dim <= dim or dim % 2:
        raise ValueError(f"invalid rotary dims: dim={dim}, effective_dim={effective_dim}")
    exponent = torch.arange(0, effective_dim, 2, device="cpu").float() / effective_dim
    theta = 1.0 / (base**exponent)
    pad = torch.zeros((dim - effective_dim) // 2, dtype=torch.float32, device="cpu")
    return torch.cat([theta, pad])


def rope_table(positions: Tensor, frequencies: Tensor, *, table_size: int) -> Tensor:
    """Map int64 positions ``[B, N]`` to a float32 ``(cos, sin)`` table ``[B, N, dim // 2, 2]``.

    A position splits as ``high * table_size + low``. Each part's angle is a float64 product
    with the float64 ``frequencies``, its cosine and sine are rounded to float32, and the two
    parts combine with the angle-sum identity in float64 before the final rounding to float32.
    """
    high = positions // table_size
    low = positions % table_size
    high_pos = (high.to(torch.float32) * table_size).double()
    low_pos = low.to(torch.float32).double()
    cos_high, sin_high = _cos_sin(high_pos[..., None] * frequencies)
    cos_low, sin_low = _cos_sin(low_pos[..., None] * frequencies)
    cos = cos_high * cos_low - sin_high * sin_low
    sin = sin_high * cos_low + cos_high * sin_low
    return torch.stack([cos, sin], dim=-1).float()


def _cos_sin(angle: Tensor) -> tuple[Tensor, Tensor]:
    return angle.cos().float().double(), angle.sin().float().double()


class RotaryTable:
    """Rotary tables of one frequency set; the float64 frequencies are cached per device.

    A plain object rather than a module: module dtype casts and moves must not touch the float32
    CPU frequencies, and the table holds no checkpoint state.
    """

    def __init__(self, *, dim: int, effective_dim: int, base: int, table_size: int) -> None:
        self.table_size = table_size
        self.frequencies = rope_frequencies(dim=dim, effective_dim=effective_dim, base=base)
        self._frequencies_on: dict[torch.device, Tensor] = {}
        self._tables = GeometryCache()

    def __call__(self, positions: Tensor) -> Tensor:
        """Float32 table ``[B, N, dim // 2, 2]`` of int64 positions ``[B, N]``."""
        device = positions.device
        if device not in self._frequencies_on:
            self._frequencies_on[device] = self.frequencies.to(device).double()
        return rope_table(positions, self._frequencies_on[device], table_size=self.table_size)

    def cached(self, positions: Tensor) -> Tensor:
        """:meth:`__call__` of ``positions``, built once per positions tensor (bounded LRU).

        Keyed by the tensor's identity and version counter, with the entry keeping the tensor alive;
        meant for the per-geometry positions of window_layout (cached themselves), so every pass of
        one geometry reads the same table. Callers only read the returned table.
        """
        return self._tables.get(tensor_key(positions), lambda: self(positions), refs=(positions,))


def apply_rope(x: Tensor, table: Tensor) -> Tensor:
    """Rotate ``x`` ``[B, H, N, D]`` by ``table`` ``[B, N, D // 2, 2]`` in float32.

    Channel ``j`` pairs with channel ``j + D // 2``. The result has the dtype of ``x``.
    """
    x0, x1 = x.float().chunk(2, dim=-1)
    seq_len, half = x0.shape[2], x0.shape[3]
    cos, sin = table.float().chunk(2, dim=-1)
    cos = cos.reshape(-1, 1, seq_len, half)
    sin = sin.reshape(-1, 1, seq_len, half)
    out = torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-2)
    return out.flatten(-2).to(x.dtype)


def fp32_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """components.layers.Fp32RMSNorm.forward: zero-centred RMSNorm (scale ``1 + weight``) in float32."""
    w = 1 + weight.float()
    out = torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps)
    return out.to(x.dtype)


@ops.op("praxis.qk_rope_norm")
def qk_rope_norm_ref(q: Tensor, k: Tensor, table: Tensor, q_norm_weight: Tensor, k_norm_weight: Tensor,
                     eps: float, num_heads: int, num_kv_heads: int, head_dim: int, *,
                     k_token_major: bool = False) -> tuple[Tensor, Tensor]:
    """GatedAttention's q / k path: heads, rotate (apply_rope), per-head Fp32RMSNorm.

    q ``[B, N, num_heads * head_dim]``, k ``[B, N, num_kv_heads * head_dim]`` (the projection outputs),
    ``table`` ``[B, N, head_dim // 2, 2]`` float32; returns q ``[B, H, N, D]``, k ``[B, Hkv, N, D]``
    (contiguous, the dtype of q / k). ``k_token_major``: k's same values as the head view of a
    contiguous ``[B, N, Hkv, D]`` buffer (the storage FlashInfer's NHD path reads beside v).
    """
    b, s = q.shape[0], q.shape[1]

    def heads(t: Tensor) -> Tensor:
        return t.reshape(b, s, -1, head_dim).permute(0, 2, 1, 3)

    kn = fp32_rms_norm(apply_rope(heads(k), table), k_norm_weight, eps)
    if k_token_major:
        kn = kn.transpose(1, 2).contiguous().transpose(1, 2)
    return fp32_rms_norm(apply_rope(heads(q), table), q_norm_weight, eps), kn
