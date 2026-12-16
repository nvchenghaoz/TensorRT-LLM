# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The text tower and the VAE as named ops: ``praxis.text_encode``, ``praxis.vae_encode``,
``praxis.vae_decode`` (their faster implementations: kernels/vae_fused.py)."""

from __future__ import annotations

import torch

from ..components.text_encoder import PraxisTextEncoder
from ..components.vae import PraxisVae
from ..runtime import ops


@ops.op("praxis.text_encode")
def text_encode_ref(encoder: PraxisTextEncoder, prompt: str) -> torch.Tensor:
    return encoder.encode(prompt)


@ops.op("praxis.vae_encode")
def vae_encode_ref(vae: PraxisVae, frames: torch.Tensor) -> torch.Tensor:
    return vae.encode(frames)


@ops.op("praxis.vae_decode")
def vae_decode_ref(vae: PraxisVae, latent: torch.Tensor, keep_last: int | None = None) -> torch.Tensor:
    frames = vae.decode(latent)
    return frames if keep_last is None else frames[frames.shape[0] - keep_last :]
