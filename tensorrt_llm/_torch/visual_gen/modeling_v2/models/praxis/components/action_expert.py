# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The action expert of Praxis-1: a small transformer that predicts the action velocity.

Even blocks cross-attend to the global tokens and the frame tokens of one encoder tap; odd blocks
self-attend among the expert tokens ``[proprio | future | actions]``. Every block has a scale-only
AdaLN on the flow time and a GEGLU MLP. Parameter names are the checkpoint key suffixes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..runtime import ops
from ..runtime import settings as praxis_settings

from ..config import PraxisArchConfig
from ..ops import dense_linear as _dense_linear  # registers praxis.dense_linear / praxis.expert_adaln_scales
from ..ops import norms as _norms  # noqa: F401  (registers the expert's norm ops)
from ..ops import expert_rope_norm as _expert_rope_norm  # noqa: F401  (registers praxis.expert_qk_rope_norm)
from ..ops import window_attention as _attention  # noqa: F401  (registers praxis.expert_attention)
from ..ops.expert_layout import (
    expert_cross_mask,
    expert_query_chunks,
    expert_query_rope_ids,
    expert_self_mask,
)
from ..ops.geometry_cache import GeometryCache, tensor_key
from ..ops.rope import RotaryTable


class ExpertGeometry(NamedTuple):
    """The action expert's per-geometry constants (read only).

    Attributes:
        tok_frame_index: ``[1, Q]`` int64 action frame of each expert token (the cond gather).
        cross_mask: ``[Q, KV]`` bool cross-attention mask.
        self_mask: ``[Q, Q]`` bool self-attention mask.
        q_table: ``[1, Q, D // 2, 2]`` float32 rotary table of the expert queries.
        k_table: ``[1, KV, D // 2, 2]`` float32 rotary table of the cross keys.
    """

    tok_frame_index: Tensor
    cross_mask: Tensor
    self_mask: Tensor
    q_table: Tensor
    k_table: Tensor


def expert_geometry_key(*, rope_ids: Tensor, **dims: int | bool) -> tuple:
    """Cache key of :class:`ExpertGeometry`: the encoder positions tensor plus every geometry field
    (passed by name, so a new field is one more keyword at the call site)."""
    return (tensor_key(rope_ids), *sorted(dims.items()))


def _padded_rows(x: Tensor, weight: Tensor, m_whole: int, segments: tuple) -> Tensor:
    """Main's bits for compact rows ``x`` ``[1, R, K]`` (fallback of the live-kv path, never expected once its
    pins are checked): the rows placed in a zero ``[1, m_whole, K]`` buffer per (src, dst, len) segment, the
    bias-free F.linear at m_whole, the same rows gathered back in compact order."""
    buf = x.new_zeros(1, m_whole, x.shape[-1])
    for src, dst, n in segments:
        buf[:, dst:dst + n].copy_(x[:, src:src + n])
    full = F.linear(buf, weight)
    return torch.cat([full[:, dst:dst + n] for src, dst, n in segments], dim=1)


def rms_norm(x: Tensor, eps: float = 1e-4) -> Tensor:
    """RMS norm without a weight: the square in the input dtype, the rest in float32
    (op praxis.expert_rms_norm; its reference is ops.norms.rms_norm)."""
    return ops.call("praxis.expert_rms_norm", x, eps)


def geglu(x: Tensor) -> Tensor:
    """``gelu_tanh(value) * gate`` of ``x = [value | gate]`` along the last dim."""
    value, gate = torch.chunk(x, 2, dim=-1)
    return F.gelu(value, approximate="tanh") * gate


class TimestepEmbedder(nn.Module):
    """Sinusoidal features ``[cos(t f), sin(t f)]`` of a flow time, then a two-layer MLP."""

    def __init__(self, dim: int, frequency_dim: int = 256, max_period: float = 10_000) -> None:
        super().__init__()
        self.frequency_dim = frequency_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(nn.Linear(frequency_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def _freqs(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        """The constant frequencies ``[half]`` in ``dtype``, built once per device and dtype."""
        cache = self.__dict__.setdefault("_freqs_on", {})
        freqs = cache.get((device, dtype))
        if freqs is None:
            half = self.frequency_dim // 2
            freqs = torch.exp(
                -math.log(self.max_period)
                * torch.arange(half, device=device, dtype=torch.float32)
                / half
            ).to(dtype=dtype)
            cache[(device, dtype)] = freqs
        return freqs

    def forward(self, t: Tensor) -> Tensor:
        freqs = self._freqs(t.device, t.dtype)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        features = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(features.to(dtype=self.mlp[0].weight.dtype))


class AdaLN(nn.Module):
    """Scale-only adaptive RMS norm ``(1 + proj(silu(cond))) * rms_norm(x)``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: Tensor, cond: Tensor) -> Tensor:
        scale = self.proj(F.silu(cond))
        # ((1 + scale.float()) * rms_norm(tokens)).to(tokens.dtype)
        return ops.call("praxis.adaln_norm", tokens, scale)


class ActionTauEncoder(nn.Module):
    """Action embedding with the flow time at the input: ``w3(silu(w2([w1(a) ++ tau(t)])))``."""

    def __init__(self, action_dim: int, dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(action_dim, dim)
        self.tau = TimestepEmbedder(dim)
        self.w2 = nn.Linear(2 * dim, dim)
        self.w3 = nn.Linear(dim, dim)

    def forward(self, actions: Tensor, tau: Tensor) -> Tensor:
        a = self.w1(actions)
        t = self.tau(tau).to(a.dtype)
        return self.w3(F.silu(self.w2(torch.cat([a, t], dim=-1))))


class ActionExpertBlock(nn.Module):
    """Attention (cross or self), then a GEGLU MLP; each behind a scale-only AdaLN on flow time."""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, is_cross: bool) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.adaln_attn = AdaLN(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.adaln_mlp = AdaLN(dim)
        self.mlp_in = nn.Linear(dim, 2 * 4 * dim)
        self.mlp_out = nn.Linear(4 * dim, dim)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        *,
        kv_source: Tensor | None,
        mask: Tensor,
        q_table: Tensor,
        k_table: Tensor,
    ) -> Tensor:
        """Update the expert tokens ``x`` ``[1, Q, dim]``.

        Args:
            x: ``[1, Q, dim]`` expert tokens.
            cond: ``[1, Q, dim]`` flow-time embedding of each token.
            kv_source: ``[1, KV, dim]`` keys and values of a cross block; None in a self block.
            mask: ``[Q, KV]`` bool, True where a query may read a key.
            q_table: ``[1, Q, head_dim // 2, 2]`` rotary table of the queries.
            k_table: ``[1, KV, head_dim // 2, 2]`` rotary table of the keys.
        """
        b, q_len, _ = x.shape
        h = self.adaln_attn(x, cond)
        k, v = self.to_kv(kv_source if self.is_cross else h).chunk(2, dim=-1)

        def split(t: Tensor) -> Tensor:
            return t.view(b, t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        # q = rms_norm(apply_rope(split(to_q(h)), q_table)); k = rms_norm(apply_rope(split(k), k_table))
        q, k = ops.call("praxis.expert_qk_rope_norm", self.to_q(h), k, q_table, k_table,
                        self.num_heads, self.head_dim)
        attn = ops.call("praxis.expert_attention", q, k, split(v), mask)
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, q_len, -1))
        return x + self.mlp_out(geglu(self.mlp_in(self.adaln_mlp(x, cond))))

    def forward_fused(
        self,
        x: Tensor,
        pending: Tensor | None,
        silu_cond: Tensor,
        *,
        kv_source: Tensor | None,
        mask: Tensor,
        q_table: Tensor,
        k_table: Tensor,
        scales: tuple[Tensor, Tensor] | None = None,
        kv: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """:meth:`forward` with its residual adds fused into the next AdaLN norm (op
        praxis.adaln_residual_norm): the block's input is ``x + pending`` (``x`` when pending is None)
        and it returns ``(x', delta)`` with ``x' + delta`` its output; ``silu_cond = F.silu(cond)``.
        ``scales``: ``(adaln_attn.proj(silu_cond), adaln_mlp.proj(silu_cond))`` when the caller has them
        (the expert's batched AdaLN GEMM, bitwise these). The same roundings at the same points as :meth:`forward`.
        ``kv``: a cross block's to_kv output ``[1, KV, 2 * inner]`` when the caller made it
        (ActionExpert._blocks_live_kv, idea 216), else to_kv(kv_source)."""
        b, q_len, _ = x.shape
        scale = self.adaln_attn.proj(silu_cond) if scales is None else scales[0]
        if pending is None:
            h = ops.call("praxis.adaln_norm", x, scale)
        else:
            x, h = ops.call("praxis.adaln_residual_norm", x, pending, scale)
        if kv is None:
            kv = self.to_kv(kv_source if self.is_cross else h)
        k, v = kv.chunk(2, dim=-1)

        def split(t: Tensor) -> Tensor:
            return t.view(b, t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q, k = ops.call("praxis.expert_qk_rope_norm", self.to_q(h), k, q_table, k_table,
                        self.num_heads, self.head_dim)
        attn = ops.call("praxis.expert_attention", q, k, split(v), mask)
        x, h = ops.call("praxis.adaln_residual_norm", x, self.to_out(attn.transpose(1, 2).reshape(b, q_len, -1)),
                        self.adaln_mlp.proj(silu_cond) if scales is None else scales[1])
        return x, self.mlp_out(geglu(self.mlp_in(h)))


class ActionExpert(nn.Module):
    """Action transformer that reads the taps of the video backbone encoder."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.expert_dim
        self.config = config
        self.rope_table = RotaryTable(
            dim=config.expert_rope_dim,
            effective_dim=config.expert_rope_effective_dim,
            base=config.expert_rope_base,
            table_size=config.expert_rope_table_size,
        )
        self.action_encoder = ActionTauEncoder(config.action_dim, dim)
        self.timestep_embedder = TimestepEmbedder(dim)
        self.future_tokens = nn.Parameter(torch.zeros(config.num_future_per_chunk, dim))
        self.future_chunk_embed = nn.Embedding(config.max_chunks, dim)
        self.proprio_token = nn.Parameter(torch.zeros(1, dim))
        self.embed_proprio = nn.Linear(config.proprio_dim, dim)
        self.tap_proj = nn.Linear(config.expert_trunk_dim, dim, bias=False)
        self.text_proj = nn.Linear(config.expert_trunk_dim, dim, bias=False)
        self.tap_norm_scale = nn.Parameter(torch.ones(config.expert_trunk_dim))
        self.blocks = nn.ModuleList(
            ActionExpertBlock(
                dim=dim,
                num_heads=config.expert_heads,
                head_dim=config.expert_head_dim,
                is_cross=i % 2 == 0,
            )
            for i in range(config.expert_layers)
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(dim, config.action_dim)

    @torch.no_grad()
    def derive_future(self) -> None:
        """Derive the future-token rows of :meth:`_expert_tokens` for every chunk count (a function of the
        weights only; a few KB, the holder layout unchanged), with the same bf16 math; call after the
        weights are loaded (PraxisTransformer.post_load_weights)."""
        self.__dict__["_future_rows_derived"] = {n: self._future_rows(n) for n in range(1, self.config.max_chunks + 1)}

    @torch.no_grad()
    def derive_adaln(self) -> None:
        """Concatenate every block's AdaLN projections (adaln_attn.proj, adaln_mlp.proj of block 0, 1, ...) into
        one weight [2 * blocks * dim, dim] and bias (copies of the weights, 64 MiB on the DROID checkpoint; the
        holder layout unchanged) for the batched AdaLN GEMM (PRAXIS_EXPERT_ADALN_BATCHED); call after the weights
        are loaded (PraxisTransformer.post_load_weights)."""
        projs = [p for blk in self.blocks for p in (blk.adaln_attn.proj, blk.adaln_mlp.proj)]
        w = torch.cat([p.weight for p in projs], dim=0).contiguous()
        b = torch.cat([p.bias for p in projs], dim=0).contiguous()
        self.__dict__["_adaln_cat"] = (w, b)

    def _adaln_scales(self, silu_cond: Tensor) -> Tensor | None:
        """Every block's AdaLN scales ``[1, Q, 2 * blocks * dim]`` from one GEMM (ops/dense_linear.py
        adaln_concat), or None (main's per-block Linear) when the setting is off, the op is not served or no
        proven pin exists for the shape."""
        if not praxis_settings.PRAXIS_EXPERT_ADALN_BATCHED or ops.selected("praxis.expert_adaln_scales") == "reference":
            return None
        cat = self.__dict__.get("_adaln_cat")
        if cat is None:
            if silu_cond.device.type != "cuda":
                return None
            self.derive_adaln()
            cat = self.__dict__["_adaln_cat"]
        if cat[0].device != silu_cond.device or cat[0].dtype != silu_cond.dtype:
            return None
        return _dense_linear.adaln_concat(silu_cond, cat[0], cat[1], self.config.expert_dim)

    def _future_rows(self, num_chunks: int) -> Tensor:
        cfg = self.config
        future = self.future_tokens[None, None].expand(1, num_chunks, -1, -1)
        future = future + self.future_chunk_embed.weight[:num_chunks][None, :, None, :].to(
            future.dtype
        )
        return future.reshape(1, num_chunks * cfg.num_future_per_chunk, cfg.expert_dim)

    @torch.no_grad()
    def forward(
        self,
        *,
        taps: Sequence[Tensor],
        embeddings: Tensor,
        rope_ids: Tensor,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
        chunk_size: int,
        noised_actions: Tensor,
        action_timesteps: Tensor,
        proprio: Tensor,
        text_kv: Tensor | None = None,
        num_dead_noised_rows: int = 0,
    ) -> Tensor:
        """Predict the action velocity ``[1, T, action_dim]`` of a window of ``T`` action tokens.

        Args:
            taps: Encoder tap outputs ``[1, S, C]`` over ``[global | noised | clean]`` (with
                ``num_dead_noised_rows``, the noised span without its first that many rows).
            embeddings: The encoder input ``[1, S, C]``.
            rope_ids: ``[1, S]`` encoder rotary positions.
            num_global: Global tokens at the start of the encoder sequence.
            num_clean_frames: Clean latent frames of the encoder sequence.
            num_noised_frames: Noised latent frames of the encoder sequence.
            tokens_per_frame: Encoder tokens per latent frame.
            chunk_size: Latent frames per chunk.
            noised_actions: ``[1, T, action_dim]``, one action token per noised frame.
            action_timesteps: ``[1, T]`` float32 flow time of each action token.
            proprio: ``[1, T, proprio_dim]`` proprio of each action token's chunk.
            text_kv: ``text_kv(embeddings, num_global)`` when the caller already has it (the
                window's memo, PraxisTransformer._act); computed here when None.
            num_dead_noised_rows: The encoder's live window (idea 148): the taps leave out the first
                that many noised rows (the noised copies of the context chunks), which only the cross
                queries of those chunks may read (expert_cross_mask), and no returned action reads
                those queries. Their kv source rows are zero (praxis.tap_norm_frames ``n_dead``); every
                other row, the geometry and the row counts are the whole window's.
        """
        cfg = self.config
        t_lat = noised_actions.shape[1]
        num_chunks = max(1, t_lat // chunk_size)
        geo = self._geometry(
            rope_ids=rope_ids,
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
            num_action_tokens=t_lat,
            chunk_size=chunk_size,
        )
        x = self._expert_tokens(
            noised_actions=noised_actions,
            action_timesteps=action_timesteps,
            proprio=proprio,
            num_chunks=num_chunks,
            chunk_size=chunk_size,
        )
        cond = self.timestep_embedder(action_timesteps.gather(1, geo.tok_frame_index)).to(x.dtype)
        cross_mask, self_mask = geo.cross_mask, geo.self_mask
        q_table, k_table = geo.q_table, geo.k_table
        if text_kv is None:
            text_kv = self.text_kv(embeddings, num_global)
        # the cross blocks' kv_source [text_kv | tap_proj(tap_norm(frames of tap))], one buffer per pass:
        # the text rows written once, each cross block's tap_proj written in place into the frame rows
        # (torch.cat([text_kv, feat]) of main, without the copies; consumed by that block's to_kv before
        # the next one overwrites it, in stream order)
        n_noised = num_noised_frames * tokens_per_frame
        n_clean = num_clean_frames * tokens_per_frame
        n_glob = text_kv.shape[1]
        silu_cond = F.silu(cond)
        # every block's AdaLN scales from one GEMM (PRAXIS_EXPERT_ADALN_BATCHED), block i's attn / mlp scales the
        # column slices 2i / 2i + 1 (read in place by the norms); None: each block's own Linear (main)
        scales_all = self._adaln_scales(silu_cond)
        pins = self._live_kv(n_glob, n_clean, n_noised, num_dead_noised_rows)
        if pins is not None:
            x = self._blocks_live_kv(pins, x, silu_cond, scales_all, taps, text_kv, num_global, n_glob, n_clean,
                                     n_noised, num_dead_noised_rows, cross_mask, self_mask, q_table, k_table)
            out = self.head(self.norm_out(x[:, -t_lat:]))
            return out + 0.0 if cfg.head_plus_zero else out
        kv_buf = torch.empty((1, n_glob + n_clean + n_noised, x.shape[-1]), dtype=x.dtype, device=x.device)
        kv_buf[:, :n_glob].copy_(text_kv)
        frames_out = kv_buf[0, n_glob:]
        dim = x.shape[-1]
        pending = None
        cross_index = 0
        for bi, block in enumerate(self.blocks):
            sc = None if scales_all is None else (scales_all[..., 2 * bi * dim:(2 * bi + 1) * dim],
                                                  scales_all[..., (2 * bi + 1) * dim:(2 * bi + 2) * dim])
            if block.is_cross:
                tap = taps[cross_index]
                if num_dead_noised_rows:
                    feat = ops.call("praxis.tap_norm_frames", tap, self.tap_norm_scale, num_global, n_noised, n_clean,
                                    num_dead_noised_rows)
                else:
                    feat = ops.call("praxis.tap_norm_frames", tap, self.tap_norm_scale, num_global, n_noised, n_clean)
                # tap_proj written in place into the kv buffer's frame rows (torch.mm(feat, W.t(), out=) on the
                # reference; a pinned cuBLASLt algorithm of the same bits under lt_pinned)
                ops.call("praxis.dense_linear", feat.reshape(n_clean + n_noised, -1), self.tap_proj.weight,
                         None, frames_out)
                x, pending = block.forward_fused(x, pending, silu_cond, kv_source=kv_buf, mask=cross_mask,
                                                 q_table=q_table, k_table=k_table, scales=sc)
                cross_index += 1
            else:
                x, pending = block.forward_fused(x, pending, silu_cond, kv_source=None, mask=self_mask,
                                                 q_table=q_table, k_table=q_table, scales=sc)
        if pending is not None:
            x = x + pending
        out = self.head(self.norm_out(x[:, -t_lat:]))
        return out + 0.0 if cfg.head_plus_zero else out

    # -----------------------------------------------------------------------------------------------------
    # Idea 216 (PRAXIS_EXPERT_LIVE_KV): with the encoder's live window (n_dead > 0) the kv source rows of the
    # dead noised copy (N0) are zero in main (tap_norm_frames' zero segment, then two bias-free GEMMs: +0.0
    # rows), so the tap GEMM and every cross block's to_kv run on the live rows only: the tap norm compact
    # ([clean | N_last]), tap_proj at its 2184 rows into a compact kv source [text | clean | N_last], to_kv
    # in two row segments written into a [KV, 2 * inner] buffer whose N0 rows are zeroed once per forward.
    # Each GEMM runs at its rows' own count with a cuBLASLt algorithm proven at warmup torch.equal to main's
    # whole-count GEMM narrowed to those rows (dense_linear.rows_linear "linear"); without every pin the
    # forward runs main's path (fail closed). Every tensor the attention reads stays bitwise main's.
    # -----------------------------------------------------------------------------------------------------
    def _live_kv(self, n_glob: int, n_clean: int, n_noised: int, n_dead: int):
        """The live forward's row-GEMM pins (tap_proj, to_kv rows [0, n_glob + n_clean), to_kv's N_last rows) or
        None (main's path). Host only; while recording (warmup) every missing key is recorded for tune_rows."""
        if not n_dead or n_dead >= n_noised or not getattr(praxis_settings, "PRAXIS_EXPERT_LIVE_KV", False):
            return None
        ok = self.__dict__.get("_live_kv_weights_ok")
        if ok is None:
            # pins are per shape; every block's weight must be an operand the pinned GEMM takes as it is
            kvw = [b.to_kv.weight for b in self.blocks if b.is_cross]
            ok = all(w.is_cuda and w.dtype is torch.bfloat16 and w.is_contiguous() and w.data_ptr() % 256 == 0
                     for w in [self.tap_proj.weight, *kvw]) and all(w.shape == kvw[0].shape for w in kvw)
            self.__dict__["_live_kv_weights_ok"] = ok
        if not ok:
            return None
        live = n_noised - n_dead
        kv = n_glob + n_clean + n_noised
        to_kv = next(b for b in self.blocks if b.is_cross).to_kv.weight
        # every key looked up (recording each missing one at warmup); the tap rows do not follow the prompt
        pins = (_dense_linear.row_pin(n_clean + live, self.tap_proj.weight, n_clean + n_noised, 0, "linear",
                                      span=1),
                _dense_linear.row_pin(n_glob + n_clean, to_kv, kv, 0, "linear"),
                _dense_linear.row_pin(live, to_kv, kv, n_glob + n_clean + n_dead, "linear"))
        ready = all(p is not None for p in pins)
        logged = self.__dict__.setdefault("_live_kv_logged", set())
        tag = (n_glob, n_clean, n_noised, n_dead, ready)
        if tag not in logged:
            logged.add(tag)
            print(f"praxis: PRAXIS_EXPERT_LIVE_KV {'engaged' if ready else 'NOT engaged (no pins: main path)'} "
                  f"n_glob={n_glob} clean={n_clean} noised={n_noised} dead={n_dead}", flush=True)
        return pins if ready else None

    def _blocks_live_kv(self, pins, x, silu_cond, scales_all, taps, text_kv, num_global, n_glob, n_clean, n_noised,
                        n_dead, cross_mask, self_mask, q_table, k_table):
        """The block loop of :meth:`forward` on the live kv rows (see above); returns x after the blocks."""
        matmul_pinned = _dense_linear.matmul_pinned
        p_tap, p_a, p_b = pins
        live = n_noised - n_dead
        kv = n_glob + n_clean + n_noised
        dim = x.shape[-1]
        a_rows = n_glob + n_clean                     # [text | clean]: kv rows [0, a_rows)
        b_at = n_glob + n_clean + n_dead              # N_last: kv rows [b_at, kv)
        w_tap = self.tap_proj.weight
        n_kv = next(b for b in self.blocks if b.is_cross).to_kv.weight.shape[0]
        # (fresh allocations: contiguous, 512-byte aligned; every row view below starts at a multiple of 2 KiB)
        kvc = torch.empty((a_rows + live, dim), dtype=x.dtype, device=x.device)   # [text | clean | N_last]
        kvc[:n_glob].copy_(text_kv[0])
        frames_c, kvc_a, kvc_b = kvc[n_glob:], kvc[:a_rows], kvc[a_rows:]
        kvo = torch.empty((kv, n_kv), dtype=x.dtype, device=x.device)
        kvo[a_rows:b_at].zero_()                      # main's N0 rows of every to_kv output: +0.0
        kvo_a, kvo_b = kvo[:a_rows], kvo[b_at:]
        kvo3, kvc3 = kvo[None], kvc[None]
        pending = None
        cross_index = 0
        for bi, block in enumerate(self.blocks):
            sc = None if scales_all is None else (scales_all[..., 2 * bi * dim:(2 * bi + 1) * dim],
                                                  scales_all[..., (2 * bi + 1) * dim:(2 * bi + 2) * dim])
            if block.is_cross:
                tap = taps[cross_index]
                feat = ops.call("praxis.tap_norm_frames", tap, self.tap_norm_scale, num_global, n_noised, n_clean,
                                n_dead, True)
                if feat.is_contiguous() and feat.data_ptr() % 256 == 0:
                    matmul_pinned(feat.view(n_clean + live, -1), w_tap, frames_c, p_tap)
                else:   # (not expected: the op's outputs are fresh allocations)
                    frames_c.copy_(_padded_rows(feat, w_tap, n_clean + n_noised,
                                                ((0, 0, n_clean), (n_clean, n_clean + n_dead, live)))[0])
                w = block.to_kv.weight
                matmul_pinned(kvc_a, w, kvo_a, p_a)
                matmul_pinned(kvc_b, w, kvo_b, p_b)
                # (kv_source: the compact rows, unread when kv is given)
                x, pending = block.forward_fused(x, pending, silu_cond, kv_source=kvc3, mask=cross_mask,
                                                 q_table=q_table, k_table=k_table, scales=sc, kv=kvo3)
                cross_index += 1
            else:
                x, pending = block.forward_fused(x, pending, silu_cond, kv_source=None, mask=self_mask,
                                                 q_table=q_table, k_table=q_table, scales=sc)
        if pending is not None:
            x = x + pending
        return x

    def _tap_features(self, tap: Tensor) -> Tensor:
        # (rms_norm(tap) * self.tap_norm_scale).to(tap.dtype)
        return self.tap_proj(ops.call("praxis.tap_norm", tap, self.tap_norm_scale))

    def _window_kv(
        self,
        *,
        taps: Sequence[Tensor],
        rope_ids: Tensor,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
    ) -> tuple[Tensor, list[Tensor]]:
        """Rope ids and per-tap frame tokens in the expert order ``[global | clean | noised]``."""
        dims = dict(
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
        )
        kv_ids = torch.cat([rope_ids[:, :num_global], self._window_frames(rope_ids, **dims)], dim=1)
        return kv_ids, [self._window_frames(t, **dims) for t in taps]

    @staticmethod
    def _window_frames(
        t: Tensor,
        *,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
    ) -> Tensor:
        """The frame tokens of ``t`` ``[1, S, ...]`` (encoder order) in the expert order ``[clean | noised]``."""
        n_noised = num_noised_frames * tokens_per_frame
        n_clean = num_clean_frames * tokens_per_frame
        noised = t[:, num_global : num_global + n_noised]
        clean = t[:, num_global + n_noised : num_global + n_noised + n_clean]
        return torch.cat([clean, noised], dim=1)

    def text_kv(self, embeddings: Tensor, num_global: int) -> Tensor:
        """The cross blocks' global keys/values source: text_proj of the encoder input's global tokens."""
        return self.text_proj(embeddings[:, :num_global])

    def _geometry(
        self,
        *,
        rope_ids: Tensor,
        num_global: int,
        num_clean_frames: int,
        num_noised_frames: int,
        tokens_per_frame: int,
        num_action_tokens: int,
        chunk_size: int,
    ) -> "ExpertGeometry":
        """The expert's per-geometry constants (masks, rotary tables, the cond gather index), built
        once per geometry and encoder positions tensor (ops.geometry_cache) and only read after."""
        cfg = self.config
        key = expert_geometry_key(
            rope_ids=rope_ids,
            num_global=num_global,
            num_clean_frames=num_clean_frames,
            num_noised_frames=num_noised_frames,
            tokens_per_frame=tokens_per_frame,
            num_action_tokens=num_action_tokens,
            chunk_size=chunk_size,
            num_future=cfg.num_future_per_chunk,
            include_noised=not cfg.clean_only_conditioning,
        )

        def build() -> ExpertGeometry:
            kv_ids, _ = self._window_kv(
                taps=(),
                rope_ids=rope_ids,
                num_global=num_global,
                num_clean_frames=num_clean_frames,
                num_noised_frames=num_noised_frames,
                tokens_per_frame=tokens_per_frame,
            )
            query_chunks = expert_query_chunks(
                num_action_tokens=num_action_tokens,
                num_future=cfg.num_future_per_chunk,
                chunk_size=chunk_size,
                device=rope_ids.device,
            )
            tok_frame = (query_chunks * chunk_size).clamp(min=0, max=num_action_tokens - 1)
            cross_mask = expert_cross_mask(
                query_chunks=query_chunks,
                chunk_size=chunk_size,
                num_global=num_global,
                num_clean_frames=num_clean_frames,
                num_noised_frames=num_noised_frames,
                tokens_per_frame=tokens_per_frame,
                include_noised=not cfg.clean_only_conditioning,
            )
            self_mask = expert_self_mask(query_chunks=query_chunks)
            q_ids = expert_query_rope_ids(
                kv_rope_ids=kv_ids,
                num_global=num_global,
                num_clean_frames=num_clean_frames,
                num_noised_frames=num_noised_frames,
                tokens_per_frame=tokens_per_frame,
                num_action_tokens=num_action_tokens,
                num_future=cfg.num_future_per_chunk,
                chunk_size=chunk_size,
            )
            return ExpertGeometry(
                tok_frame_index=tok_frame[None].expand(1, -1),
                cross_mask=cross_mask,
                self_mask=self_mask,
                q_table=self.rope_table(q_ids),
                k_table=self.rope_table(kv_ids),
            )

        cache = self.__dict__.setdefault("_geometry_cache", GeometryCache())
        return cache.get(key, build, refs=(rope_ids,))

    def _expert_tokens(
        self,
        *,
        noised_actions: Tensor,
        action_timesteps: Tensor,
        proprio: Tensor,
        num_chunks: int,
        chunk_size: int,
    ) -> Tensor:
        """The expert sequence ``[proprio | future | actions]``."""
        cfg = self.config
        act = self.action_encoder(noised_actions, action_timesteps)
        derived = self.__dict__.get("_future_rows_derived")
        future = derived.get(num_chunks) if derived is not None else None
        if future is None or future.device != act.device or future.dtype != self.future_tokens.dtype:
            future = self._future_rows(num_chunks)
        index = torch.arange(num_chunks, device=act.device) * chunk_size
        prop = self.proprio_token[None].expand(1, num_chunks, -1).to(act.dtype)
        prop = prop + self.embed_proprio(proprio[:, index].to(prop.dtype))
        return torch.cat([prop, future.to(act.dtype), act], dim=1)
