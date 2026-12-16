# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 DiT: video backbone plus action expert over one chunk-causal window."""

from __future__ import annotations

import os

import torch
from torch import Tensor, nn

from ..runtime import settings as _praxis_settings

from ..config import PraxisArchConfig
from ..ops.geometry_cache import tensor_key
from .action_expert import ActionExpert
from .backbone import PraxisBackbone
from .layers import MoEFeedForward, RowCache, Transformer

_EXPERT_STREAMS: dict[int, torch.cuda.Stream] = {}


def expert_stream(device: torch.device) -> torch.cuda.Stream | None:
    """The action expert's side stream on ``device`` when PRAXIS_EXPERT_STREAM is on (read per call; the
    environment variable of that name, when set, overrides the settings profile), else None."""
    if device.type != "cuda":
        return None
    env = os.environ.get("PRAXIS_EXPERT_STREAM")
    on = env not in ("", "0") if env is not None else bool(getattr(_praxis_settings, "PRAXIS_EXPERT_STREAM", False))
    if not on:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    side = _EXPERT_STREAMS.get(idx)
    if side is None:
        side = _EXPERT_STREAMS[idx] = torch.cuda.Stream(device=idx)
    return side


class _Fork:
    """``with fork:`` queues its work on ``side`` after everything queued on the current stream so far;
    ``join(*outputs)`` makes the current stream wait for it and marks the outputs (allocated on ``side``) as
    used on the current stream, so the caching allocator does not hand their memory out before those uses."""

    def __init__(self, side: torch.cuda.Stream):
        self.side, self.main = side, torch.cuda.current_stream(side.device)
        self._ctx = None

    def __enter__(self):
        self.side.wait_stream(self.main)
        self._ctx = torch.cuda.stream(self.side)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)

    def join(self, *outputs: Tensor | None) -> None:
        self.main.wait_stream(self.side)
        for t in outputs:
            if t is not None:
                t.record_stream(self.main)


class PraxisTransformer(nn.Module):
    """Video backbone plus action expert; parameter and buffer names equal the checkpoint keys.

    Build it, load a checkpoint state dict (``strict=True``), move it to its device, then call
    :meth:`post_load_weights` once before the first forward. The bf16 checkpoints keep
    ``*.ffn.expert_bias`` in float32; a module dtype cast leaves that buffer in float32.
    """

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = PraxisBackbone(config)
        self.action_expert = ActionExpert(config)

    def post_load_weights(self) -> None:
        """Lay the routed expert banks out for the MoE implementation (see ``prepare_experts``) and
        derive the decoder's concatenated modulator weights (``Transformer.pack_modulators``, +226 MB
        on the DROID checkpoint; derived tensors, the holder layout is unchanged)."""
        for module in self.modules():
            if isinstance(module, MoEFeedForward):
                module.prepare_experts()
            elif isinstance(module, Transformer):
                module.pack_modulators()
        self.action_expert.derive_future()
        from ..runtime import settings as praxis_settings
        if praxis_settings.PRAXIS_EXPERT_ADALN_BATCHED:
            self.action_expert.derive_adaln()   # the batched AdaLN GEMM's concatenated weight (+64 MiB, derived)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        *,
        anchor: Tensor,
        clean: Tensor | None,
        noised_actions: Tensor,
        action_timestep: Tensor,
        proprio: Tensor,
        decode: bool = True,
        act: bool = True,
        expert_memo: dict | None = None,
        encoder_memo: dict | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Velocity of the window: ``(video, action)``, None for a part that is not computed.

        Args:
            hidden_states: ``[1, C, K * F, h, w]`` noised video latent of the K chunks
                (``C = latent_channels``, the 2x2-patched policy latent).
            encoder_hidden_states: ``[1, L, text_dim]`` text encoder states.
            timestep: ``[1, K]`` flow time of each chunk, in the model dtype.
            anchor: ``[1, C, 1, h, w]`` latent of the anchor frame.
            clean: ``[1, C, (K - 1) * F, h, w]`` clean latents of chunks 0 to K-2, or None when
                ``K == 1``.
            noised_actions: ``[1, K * F, action_dim]`` noised actions, one token per latent frame.
            action_timestep: ``[1, K]`` float32 flow time of the actions of each chunk.
            proprio: ``[1, K, proprio_dim]`` boundary pose of each chunk.
            decode: Run the decoder tower and return the video velocity.
            act: Run the action expert and return the action velocity.
            expert_memo: A dict that lives for one window (PraxisModel._velocity makes one per call):
                the action expert's text_proj of the global tokens is computed once per text and
                anchor of the window and reused by its later passes (the same computation).
            encoder_memo: The call's encoder row caches (:meth:`forward_pair`): a guided pass whose
                text, anchor and clean context have a filled cache from this call's first step (the
                guided-only last step of PRAXIS_SKIP_DEAD_VIDEO) runs the encoder over its noised rows
                only (bitwise the same outputs). This method never makes a cache.

        Returns:
            The video velocity ``[1, C, K * F, h, w]`` and the action velocity
            ``[1, K * F, action_dim]``, in the model dtype.
        """
        cache = None
        if encoder_memo is not None:
            cache = self._row_cache(encoder_memo, 0, encoder_hidden_states, anchor, clean, hidden_states,
                                    timestep, act, create=False)
        cond, taps = self.backbone.encoder.forward_many(
            texts=[encoder_hidden_states],
            anchor=anchor,
            clean=clean,
            noised=hidden_states,
            timesteps=timestep,
            row_caches=None if cache is None else [cache],
        )[0]
        side = expert_stream(hidden_states.device) if (decode and act) else None
        if side is not None:
            # PRAXIS_EXPERT_STREAM: the action expert (it reads only the taps) beside the decoder tower
            fork = _Fork(side)
            with fork:
                action = self._act(taps, noised_actions, action_timestep, proprio,
                                   memo=expert_memo, memo_key=(encoder_hidden_states, anchor))
            video = self.backbone.decoder(noised=hidden_states, cond=cond, timesteps=timestep)
            fork.join(action)
            return video, action
        video = None
        if decode:
            video = self.backbone.decoder(noised=hidden_states, cond=cond, timesteps=timestep)
        if not act:
            return video, None
        return video, self._act(taps, noised_actions, action_timestep, proprio,
                                memo=expert_memo, memo_key=(encoder_hidden_states, anchor))

    @torch.no_grad()
    def forward_pair(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        uncond_hidden_states: Tensor,
        timestep: Tensor,
        *,
        anchor: Tensor,
        clean: Tensor | None,
        noised_actions: Tensor,
        action_timestep: Tensor,
        proprio: Tensor,
        decode_uncond: bool = True,
        act_uncond: bool = True,
        expert_memo: dict | None = None,
        decode: bool = True,
        encoder_memo: dict | None = None,
        rows_uncond: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor | None, Tensor | None]:
        """The guided pass (``encoder_hidden_states``, video and actions) and the unguided pass
        (``uncond_hidden_states``, the parts asked for) of one window state, batched: each tower runs
        the two sequences in lockstep, so a MoE layer reads its expert banks once for both. Each
        output equals the one :meth:`forward` returns for that pass. ``decode=False`` skips the
        guided pass's decoder tower too (its video None; the sampler's last step when no video is
        returned).

        ``encoder_memo``: a dict that lives for one call (PraxisModel._velocity, with
        PRAXIS_ENCODER_ROW_CACHE): the encoder's row cache of each pass (layers.RowCache, keyed by
        the pass, its text and the window), filled by the call's first step and read by its later
        steps, which then run only the noised encoder rows (bitwise the same outputs).
        ``rows_uncond=False`` (the sampler: no later step of this call runs the unguided pass) keeps
        no unguided cache; then only the guided pass's is made (the guided-only last step reads it).

        Returns:
            ``(video, action, video_uncond, action_uncond)``; the parts not asked for are None.
        """
        caches = None
        if encoder_memo is not None:
            guided = self._row_cache(encoder_memo, 0, encoder_hidden_states, anchor, clean, hidden_states,
                                     timestep, True)
            unguided = None
            if rows_uncond or guided.filled:
                unguided = self._row_cache(encoder_memo, 1, uncond_hidden_states, anchor, clean, hidden_states,
                                           timestep, act_uncond, create=not guided.filled)
            if unguided is not None and unguided.filled == guided.filled:
                caches = [guided, unguided]
            elif not guided.filled:
                # step 1 without an unguided cache: the guided pass keeps its rows, the unguided pass
                # runs the whole window as without caches (a placeholder that keeps nothing)
                caches = [guided, RowCache(keep_taps=False, keep=False)]
        encoded = self.backbone.encoder.forward_many(
            texts=[encoder_hidden_states, uncond_hidden_states],
            anchor=anchor,
            clean=clean,
            noised=hidden_states,
            timesteps=timestep,
            row_caches=caches,
            # the unguided pass's taps are read only when its actions are (idea 212: else its last block runs
            # only the rows its conditioning reads)
            read_taps=[True, bool(act_uncond)],
        )
        (cond, taps), (cond_u, taps_u) = encoded

        def decode_both():
            video = video_u = None
            if decode:
                conds = [cond, cond_u] if decode_uncond else [cond]
                videos = self.backbone.decoder.forward_many(noised=hidden_states, conds=conds, timesteps=timestep)
                video, video_u = videos[0], (videos[1] if decode_uncond else None)
            elif decode_uncond:
                video_u = self.backbone.decoder(noised=hidden_states, cond=cond_u, timesteps=timestep)
            return video, video_u

        def act_both():
            action = self._act(taps, noised_actions, action_timestep, proprio,
                               memo=expert_memo, memo_key=(encoder_hidden_states, anchor))
            action_u = (
                self._act(taps_u, noised_actions, action_timestep, proprio,
                          memo=expert_memo, memo_key=(uncond_hidden_states, anchor))
                if act_uncond else None
            )
            return action, action_u

        side = expert_stream(hidden_states.device) if (decode or decode_uncond) else None
        if side is not None:
            # PRAXIS_EXPERT_STREAM: the action expert reads only the encoder's taps, so while a decoder tower
            # runs it goes on a side stream beside it (the same kernels on the same inputs), joined before the
            # velocities return. With no decoder to overlap it stays on the current stream.
            fork = _Fork(side)
            with fork:
                action, action_u = act_both()
            video, video_u = decode_both()
            fork.join(action, action_u)
        else:
            video, video_u = decode_both()
            action, action_u = act_both()
        return video, action, video_u, action_u

    @staticmethod
    def _row_cache(memo: dict, role: int, text: Tensor, anchor: Tensor, clean: Tensor | None,
                   hidden_states: Tensor, timestep: Tensor, keep_taps: bool, create: bool = True) -> RowCache | None:
        """The call's row cache of pass ``role`` (0 guided, 1 unguided; each pass has its own even when
        both texts are one tensor) over this text, anchor and clean context (the same tensors) and
        window shape. ``create``: a new one when there is none; otherwise None unless a filled one is
        there (with taps kept when ``keep_taps``)."""
        key = ("encoder_rows", role, tensor_key(text), tensor_key(anchor),
               None if clean is None else tensor_key(clean), tuple(hidden_states.shape), tuple(timestep.shape))
        hit = memo.get(key)
        if hit is not None and hit[0][0] is text and hit[0][1] is anchor and hit[0][2] is clean:
            if create and hit[1].keep_taps == keep_taps:
                return hit[1]
            if not create:
                return hit[1] if hit[1].filled and (hit[1].keep_taps or not keep_taps) else None
        if not create:
            return None
        cache = RowCache(keep_taps=keep_taps)
        memo[key] = ((text, anchor, clean), cache)
        return cache

    def _act(self, taps, noised_actions: Tensor, action_timestep: Tensor, proprio: Tensor,
             memo: dict | None = None, memo_key: tuple[Tensor, ...] = ()) -> Tensor:
        chunk = taps.frames_per_chunk
        text_kv = None
        if memo is not None:
            # taps.embeddings[:, :num_global] = [registers | project(anchor) | text MLP(text)]: the
            # same values on every pass of the window with this text and anchor.
            key = (*(tensor_key(t) for t in memo_key), taps.num_global)
            hit = memo.get(key)
            if hit is not None and all(a is b for a, b in zip(hit[0], memo_key)):
                text_kv = hit[1]
            else:
                text_kv = self.action_expert.text_kv(taps.embeddings, taps.num_global)
                memo[key] = (memo_key, text_kv)
        return self.action_expert(
            taps=taps.taps,
            embeddings=taps.embeddings,
            rope_ids=taps.rope_ids,
            num_global=taps.num_global,
            num_clean_frames=taps.num_clean_frames,
            num_noised_frames=taps.num_noised_frames,
            tokens_per_frame=taps.tokens_per_frame,
            chunk_size=chunk,
            noised_actions=noised_actions.to(taps.embeddings.dtype),
            action_timesteps=action_timestep.repeat_interleave(chunk, dim=1),
            proprio=proprio.to(taps.embeddings.dtype).repeat_interleave(chunk, dim=1),
            text_kv=text_kv,
            num_dead_noised_rows=taps.dead_noised_rows,
        )
