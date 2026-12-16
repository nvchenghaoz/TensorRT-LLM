# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The two-tower video backbone of Praxis-1 over one chunk-causal window.

One call denoises ``K`` chunks of the window jointly. The encoder tower reads
``[registers | anchor | text | noised | clean]`` at the 2x2-patched latent resolution and
returns the conditioning tokens of the noised chunks plus the taps the action expert reads. The
decoder tower reads ``[registers | noised]`` at full latent resolution, modulated per token by the
upsampled encoder output, and returns the video velocity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..runtime import ops
from ..runtime import settings as praxis_settings

from ..config import PraxisArchConfig
from ..ops.window_layout import (WindowLayout, decoder_positions, decoder_positions_live, encoder_positions,
                                 encoder_positions_live)
from ..ops import dense_linear as _dense_linear
from ..ops.moe import rows_route_ready
from .layers import (DEAD_CONTEXT_SERVED_OPS, LAST_BLOCK_LIVE_SERVED_OPS, RowCache, Transformer, ZeroCenteredRMSNorm,
                     rows_ops_served)

TEXT = "TextEncodingTensor"
VIDEO = "VideoTensor"

# Tests only (check_praxis case_dead_context_rows, the tiny DiT): True lets the decoder's live window (idea 170) run
# on any op selection; served code never sets it.
DEAD_CONTEXT_ANY_OPS = [False]


@dataclass(frozen=True)
class EncoderTaps:
    """What the action expert reads from one encoder pass; spans are in the sequence order.

    Attributes:
        taps: Outputs ``[1, N, C]`` of the tap blocks.
        embeddings: The encoder input ``[1, N, C]``; the expert reads its global tokens.
        rope_ids: ``[1, N]`` encoder rotary positions.
        num_global: Registers, anchor and text tokens at the start of the sequence.
        frames_per_chunk: Latent frames per chunk.
        tokens_per_frame: Encoder tokens per latent frame.
        num_noised_frames: Noised latent frames (all chunks).
        num_clean_frames: Clean latent frames (all chunks but the last).
        dead_noised_rows: Rows at the start of the noised span that the taps and embeddings leave out
            (idea 148, the encoder's live window: the noised copies of the context chunks, which only
            the expert's dead queries read); 0 for a whole window. ``rope_ids`` stays the whole window's.
    """

    taps: list[Tensor]
    embeddings: Tensor
    rope_ids: Tensor
    num_global: int
    frames_per_chunk: int
    tokens_per_frame: int
    num_noised_frames: int
    num_clean_frames: int
    dead_noised_rows: int = 0


class TimestepEmbedding(nn.Module):
    """Fixed random Fourier features of the flow time (checkpoint buffers)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.zeros(1, dim))
        self.register_buffer("phases", torch.zeros(1, dim))

    def forward(self, t: Tensor) -> Tensor:
        x = t[..., None].float() * self.freqs.float() + self.phases.float()
        return (x.to(t.dtype) * 2 * torch.pi).cos() * 0.5


class TextProjection(nn.Module):
    """MLP from text encoder states to backbone tokens."""

    def __init__(self, c_in: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(c_in, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            ZeroCenteredRMSNorm(dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class VideoInputProjection(nn.Module):
    """Linear map of the latent channels of ``[B, C, T, h, w]`` to tokens ``[B, T, h, w, dim]``."""

    def __init__(self, c_in: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(c_in, dim)

    def forward(self, v: Tensor) -> Tensor:
        return self.proj(v.movedim(1, -1))


class EncoderOutputProjection(nn.Module):
    """Linear map of the encoder tokens of the noised frames to the decoder conditioning."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class DecoderOutputProjection(nn.Module):
    """RMS norm and linear map of decoder tokens to latent channels."""

    def __init__(self, dim: int, c_out: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(ZeroCenteredRMSNorm(dim), nn.Linear(dim, c_out))

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def unpatch(x: Tensor, patch_size: tuple[int, int]) -> Tensor:
    """Move the channel patch of ``[B, C * ph * pw, T, h, w]`` into space: ``[B, C, T, H, W]``."""
    b, c, t, h, w = x.shape
    ph, pw = patch_size
    x = x.view(b, c // (ph * pw), ph, pw, t, h, w)
    return x.permute(0, 1, 4, 5, 2, 6, 3).reshape(b, -1, t, h * ph, w * pw)


def patch(x: Tensor, patch_size: tuple[int, int]) -> Tensor:
    """Move ``(ph, pw)`` spatial patches of ``[B, C, T, H, W]`` into channels.

    Channel ``c * ph * pw + i * pw + j`` of the result holds pixel ``(y * ph + i, x * pw + j)`` of
    channel ``c`` at ``(y, x)``.
    """
    b, c, t, hh, ww = x.shape
    ph, pw = patch_size
    x = x.view(b, c, t, hh // ph, ph, ww // pw, pw)
    return x.permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * ph * pw, t, hh // ph, ww // pw)


def _core(
    config: PraxisArchConfig, *, depth: int, num_dense: int, mod_dim: int | None
) -> Transformer:
    return Transformer(
        depth=depth,
        num_dense=num_dense,
        dim=config.dim,
        head_dim=config.head_dim,
        num_kv_heads=config.num_kv_heads,
        dense_hidden=config.dense_ffn_hidden,
        expert_hidden=config.expert_hidden,
        num_experts=config.num_routed_experts,
        top_k=config.top_k,
        routed_scaling_factor=config.routed_scaling_factor,
        mod_dim=mod_dim,
        rope_effective_dim=config.rope_effective_dim,
        rope_base=config.rope_base,
        rope_table_size=config.rope_table_size,
        flex_backend=config.attention_backend,
    )


class EncoderTower(nn.Module):
    """The encoder tower at the 2x2-patched latent resolution; its taps feed the action expert."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.dim
        self.config = config
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, dim))
        self.t_embedding = TimestepEmbedding(config.timestep_dim)
        self.t_proj = nn.ModuleDict({VIDEO: nn.Linear(config.timestep_dim, 2 * dim)})
        self.input_projections = nn.ModuleDict(
            {
                TEXT: TextProjection(config.text_dim, dim),
                VIDEO: VideoInputProjection(config.latent_channels, dim),
            }
        )
        self.output_projections = nn.ModuleDict({VIDEO: EncoderOutputProjection(dim)})
        self.core = _core(
            config,
            depth=config.encoder_depth,
            num_dense=len(config.encoder_dense_blocks),
            mod_dim=None,
        )

    def _modulated(
        self, tokens: Tensor, t: Tensor, *, num_chunks: int, chunk_tokens: int
    ) -> Tensor:
        shift, scale = self.t_proj[VIDEO](self.t_embedding(t)).chunk(2, dim=-1)
        return ops.call(
            "praxis.modulate_rows", tokens, shift[:, :num_chunks], scale[:, :num_chunks], chunk_tokens
        )

    def forward(
        self,
        *,
        text: Tensor,
        anchor: Tensor,
        clean: Tensor | None,
        noised: Tensor,
        timesteps: Tensor,
    ) -> tuple[Tensor, EncoderTaps]:
        """Encode K noised chunks with the clean copies of chunks 0 to K-2.

        Args:
            text: ``[1, L, text_dim]`` text encoder states.
            anchor: ``[1, C, 1, h, w]`` latent of the anchor frame.
            clean: ``[1, C, (K - 1) * F, h, w]`` clean latents, or None when ``K == 1``.
            noised: ``[1, C, K * F, h, w]`` noised latents.
            timesteps: ``[1, K]`` flow time of each chunk, in the model dtype.

        Returns:
            The conditioning tokens ``[1, K * F, h, w, dim]`` of the noised chunks and the taps.
        """
        return self.forward_many(
            texts=[text], anchor=anchor, clean=clean, noised=noised, timesteps=timesteps
        )[0]

    def forward_many(
        self,
        *,
        texts: list[Tensor],
        anchor: Tensor,
        clean: Tensor | None,
        noised: Tensor,
        timesteps: Tensor,
        row_caches: list[RowCache] | None = None,
        read_taps: list[bool] | None = None,
    ) -> list[tuple[Tensor, EncoderTaps]]:
        """:meth:`forward` of one window under several text conditions, the sequences in lockstep
        (``Transformer.forward_many``: per-sequence attention, one routed-experts call over all
        tokens). The video tokens do not depend on the text and are built once.

        ``row_caches`` (idea 36): one :class:`~.layers.RowCache` per text (its guidance pass of this
        window of this call), all empty or all filled. Empty: the window runs as without them and each
        keeps its rows outside the noised rows (globals, clean frames: no timestep, and the window mask
        lets them read no noised row). Filled: only the noised rows run (:meth:`_noised_rows`), the
        same outputs bitwise. Either way only when every op of the rows step has its proven served
        implementation (layers.rows_ops_served) and, filled, the router's whole-window splits are
        resolved; otherwise the whole window runs, nothing kept or read.

        ``read_taps`` (idea 212, PRAXIS_ENCODER_LAST_BLOCK_LIVE): per text, whether anything reads that pass's
        taps (False: the unguided pass whose action expert does not run). Such a pass's last block runs only
        its noised rows, the only rows of its output read (the decoder conditioning, :meth:`_cond`), when
        :meth:`_last_block_live` allows; that pass's taps of the last block are None."""
        num_chunks = int(timesteps.shape[1])
        frames, height, width = (int(d) for d in noised.shape[2:])
        chunk = frames // num_chunks
        n_clean_frames = 0 if clean is None else int(clean.shape[2])
        if frames % num_chunks or n_clean_frames != (num_chunks - 1) * chunk:
            raise ValueError(
                f"{frames} noised and {n_clean_frames} clean frames do not make {num_chunks} chunks"
            )
        tpf = height * width
        if row_caches is not None:
            if len(row_caches) != len(texts) or len({id(c) for c in row_caches}) != len(row_caches):
                raise ValueError("one row cache per text")
            key = (frames, tpf, chunk, n_clean_frames)
            if not rows_ops_served() or len({c.filled for c in row_caches}) != 1:
                row_caches = None
            elif row_caches[0].filled:
                if any(c.meta.get("key") != key + (int(t.shape[1]),) for c, t in zip(row_caches, texts)):
                    raise ValueError("a row cache of another window")
                if rows_route_ready([c.num_tokens for c in row_caches], self.config.dim, noised.device):
                    return self._noised_rows(noised=noised, timesteps=timesteps, row_caches=row_caches,
                                             chunk=chunk, tpf=tpf, n_clean_frames=n_clean_frames)
                row_caches = None
        project = self.input_projections[VIDEO]
        noised_tok = project(noised)
        anchor_tok = project(anchor).flatten(1, -2)
        num_globals = [int(self.registers.size(1)) + int(anchor_tok.shape[1]) + int(t.shape[1]) for t in texts]
        # idea 148: in a window of K > 1 chunks, the noised copies of chunks 0..K-2 are read only by
        # themselves (window mask) and by the expert's queries of those chunks, which no returned output
        # reads: the encoder runs the live window [global | noised chunk K-1 | clean] (0: the whole one)
        dead_frames = self._dead_frames(num_chunks=num_chunks, chunk=chunk, frames=frames,
                                        n_clean_frames=n_clean_frames, tpf=tpf, num_globals=num_globals,
                                        device=noised.device)
        dead = dead_frames * tpf
        noised_rows = self._modulated(
            noised_tok.flatten(1, -2),
            timesteps,
            num_chunks=num_chunks,
            chunk_tokens=chunk * tpf,
        )
        if dead:
            # the whole noised span's modulation (row-wise), then its live rows
            noised_rows = noised_rows.narrow(1, dead, frames * tpf - dead)
        video = [noised_rows]
        if clean is not None:
            video.append(
                self._modulated(
                    project(clean).flatten(1, -2),
                    torch.zeros_like(timesteps),
                    num_chunks=num_chunks - 1,
                    chunk_tokens=chunk * tpf,
                )
            )
        xs, rope_ids, layouts, expert_ids = [], [], [], []
        for text in texts:
            x = torch.cat(
                [self.registers, anchor_tok, self.input_projections[TEXT](text), *video], dim=1
            )
            num_global = x.shape[1] - (frames - dead_frames + n_clean_frames) * tpf
            xs.append(x)
            _dense_linear.note_text_window(int(x.shape[1]))   # idea 230: host-only, while warmup records
            geometry = dict(
                num_registers=self.registers.size(1),
                anchor_hw=(int(anchor.shape[3]), int(anchor.shape[4])),
                num_text=text.shape[1],
                frames=frames,
                height=height,
                width=width,
                num_clean_frames=n_clean_frames,
                device=x.device,
            )
            ids = encoder_positions(**geometry)
            expert_ids.append(ids)   # the expert reads the whole window's positions
            rope_ids.append(ids if not dead else encoder_positions_live(**geometry, dead_frames=dead_frames))
            layouts.append(
                WindowLayout(
                    num_global=num_global,
                    frames=frames - dead_frames,
                    tokens_per_frame=tpf,
                    chunk_frames=chunk,
                    num_clean_frames=n_clean_frames,
                    first_chunk=dead_frames // chunk,
                )
            )
        live_last = self._last_block_live(read_taps, layouts, noised.device) if len(xs) > 1 else None
        if row_caches is not None:
            for c, x, ids, layout, text, eids in zip(row_caches, xs, rope_ids, layouts, texts, expert_ids):
                # the span: the live noised rows; num_tokens: the whole window's (the row-count GEMMs and
                # the router's split are issued at it)
                c.set_span(layout.num_global, (frames - dead_frames) * tpf, layout.full_tokens)
                c.meta = dict(key=(frames, tpf, chunk, n_clean_frames, int(text.shape[1])), embeddings=x,
                              rope_ids=ids, layout=layout, expert_rope_ids=eids, dead_rows=dead)
            ran = self.core.forward_many(
                xs, rope_ids=rope_ids, layouts=layouts, tap_blocks=self.config.tap_blocks, row_caches=row_caches,
                live_last=live_last,
            )
        elif live_last is not None:
            ran = self.core.forward_many(
                xs, rope_ids=rope_ids, layouts=layouts, tap_blocks=self.config.tap_blocks, live_last=live_last
            )
        elif len(xs) == 1 and not dead:
            ran = [
                self.core(
                    xs[0], rope_ids=rope_ids[0], layout=layouts[0], tap_blocks=self.config.tap_blocks
                )
            ]
        else:
            # (a live window always takes the lockstep path: its router gets the whole window's split)
            ran = self.core.forward_many(
                xs, rope_ids=rope_ids, layouts=layouts, tap_blocks=self.config.tap_blocks
            )
        return self._results(ran, xs, expert_ids, layouts, noised_tok.shape[:-1], chunk=chunk, tpf=tpf,
                             frames=frames, n_clean_frames=n_clean_frames, whole=True, dead_rows=dead,
                             live_last=live_last)

    def _last_block_live(self, read_taps: list[bool] | None, layouts: list[WindowLayout],
                         device: torch.device) -> list[tuple[int, int] | None] | None:
        """Idea 212 (PRAXIS_ENCODER_LAST_BLOCK_LIVE, read per call; coach note 3373): per pass, None or the
        ``(start, rows)`` of its noised rows, the only rows of the last block's output that anything reads in
        a pass whose taps nobody reads (``read_taps`` False: its action expert does not run): the decoder
        conditioning reads only the noised rows (:meth:`_cond`), and the last block's tap feeds only the
        expert. Its global and clean rows' k / v stay (the noised queries read them). Only when every op of
        that rows step has its proven served implementation (layers.LAST_BLOCK_LIVE_SERVED_OPS: the row-cached
        step's ops at this layout and start) and the router's split of every pass's whole window is resolved
        (each row keeps its whole window's routing); else None (main's whole last block). Host-side only."""
        if (read_taps is None or all(read_taps) or len(read_taps) != len(layouts)
                or not bool(praxis_settings.PRAXIS_ENCODER_LAST_BLOCK_LIVE) or not rows_ops_served(LAST_BLOCK_LIVE_SERVED_OPS)):
            return None
        if not rows_route_ready([lay.full_tokens for lay in layouts], self.config.dim, device):
            return None
        return [None if read else (lay.num_global, lay.frames * lay.tokens_per_frame)
                for read, lay in zip(read_taps, layouts)]

    def _dead_frames(self, *, num_chunks: int, chunk: int, frames: int, n_clean_frames: int, tpf: int,
                     num_globals: list[int], device: torch.device) -> int:
        """The noised frames the encoder leaves out of this window (idea 148, PRAXIS_ENCODER_LIVE_ROWS, read per
        call): the K - 1 context chunks' (K > 1), when every op of the live window has its proven served
        implementation (layers.rows_ops_served; the reference ops and traces run the whole window) and the
        router's split of each pass's whole window is resolved (its probe, started here without a host sync
        when new, lands while this call runs the whole window); else 0. Host-side shapes only."""
        if num_chunks < 2 or not bool(praxis_settings.PRAXIS_ENCODER_LIVE_ROWS) or not rows_ops_served():
            return 0
        full = [g + (frames + n_clean_frames) * tpf for g in num_globals]
        if not rows_route_ready(full, self.config.dim, device, probe=True):
            return 0
        return (num_chunks - 1) * chunk

    def _noised_rows(self, *, noised: Tensor, timesteps: Tensor, row_caches: list[RowCache], chunk: int,
                     tpf: int, n_clean_frames: int) -> list[tuple[Tensor, EncoderTaps]]:
        """:meth:`forward_many` with filled row caches: the noised rows of every pass in lockstep over
        the kept rows (Transformer.forward_many with row_caches). The noised rows' input is built as
        in the whole window (the same projection and timestep modulation) and written into each kept
        encoder input, the taps' ``embeddings``."""
        num_chunks = int(timesteps.shape[1])
        frames = int(noised.shape[2])
        noised_tok = self.input_projections[VIDEO](noised)
        rows = self._modulated(noised_tok.flatten(1, -2), timesteps, num_chunks=num_chunks,
                               chunk_tokens=chunk * tpf)
        # a live window's caches (idea 148; one decision for all passes of the window): its span is the
        # live noised rows
        dead = int(row_caches[0].meta.get("dead_rows", 0))
        if any(int(c.meta.get("dead_rows", 0)) != dead for c in row_caches):
            raise ValueError("row caches of one window with different live spans")
        if dead:
            rows = rows.narrow(1, dead, frames * tpf - dead)
        xs, rope_ids, layouts, embeddings, expert_ids = [], [], [], [], []
        for c in row_caches:
            x = c.meta["embeddings"]
            x.narrow(1, c.start, c.rows).copy_(rows)
            xs.append(rows)
            embeddings.append(x)
            rope_ids.append(c.meta["rope_ids"])
            expert_ids.append(c.meta.get("expert_rope_ids", c.meta["rope_ids"]))
            layouts.append(c.meta["layout"])
        ran = self.core.forward_many(xs, rope_ids=rope_ids, layouts=layouts, tap_blocks=self.config.tap_blocks,
                                     row_caches=row_caches)
        return self._results(ran, embeddings, expert_ids, layouts, noised_tok.shape[:-1], chunk=chunk, tpf=tpf,
                             frames=frames, n_clean_frames=n_clean_frames, whole=False, dead_rows=dead)

    def _cond(self, noised_out: Tensor, cond_shape, *, rows: int, dead_rows: int) -> Tensor:
        """The decoder conditioning ``[*cond_shape, C]`` of the encoder's noised rows ``noised_out``
        ``[1, rows - dead_rows, C]`` (the live ones). A live window (``dead_rows`` > 0, idea 148) runs the
        output projection at the whole noised span's row count, where cuBLAS picks the whole window's
        kernel: the live rows after zero rows in place of the dead ones (whose conditioning only the
        decoder's rows of those chunks read, which no returned output reads). (A hook for a caller that
        reads no conditioning, idea 155, goes here.)"""
        if dead_rows:
            buf = noised_out.new_empty(1, rows, noised_out.shape[-1])
            buf[:, :dead_rows].zero_()
            buf[:, dead_rows:].copy_(noised_out)
            noised_out = buf
        if self.config.encoder_zero_add:
            noised_out = noised_out + 0.0   # only these rows are read: exact
        return self.output_projections[VIDEO](noised_out).view(*cond_shape, -1)

    def _results(self, ran, xs, rope_ids, layouts, cond_shape, *, chunk: int, tpf: int, frames: int,
                 n_clean_frames: int, whole: bool, dead_rows: int = 0,
                 live_last: list[tuple[int, int] | None] | None = None) -> list[tuple[Tensor, EncoderTaps]]:
        """(conditioning, taps) per sequence; ``whole``: the outputs are whole (live) windows, else the
        noised rows of the span only (as is a ``live_last`` sequence's, idea 212). ``rope_ids``: the whole
        window's positions (the expert's)."""
        results = []
        live_last = live_last or [None] * len(ran)
        for (out, taps), x, ids, layout, sp in zip(ran, xs, rope_ids, layouts, live_last):
            num_global = layout.num_global
            if sp is not None and (sp[0] != num_global or out.shape[1] != frames * tpf - dead_rows):
                raise ValueError(f"a live last block's rows {sp} are not the noised rows of {layout}")
            noised_out = out.narrow(1, num_global, frames * tpf - dead_rows) if whole and sp is None else out
            cond = self._cond(noised_out, cond_shape, rows=frames * tpf, dead_rows=dead_rows)
            results.append(
                (
                    cond,
                    EncoderTaps(
                        taps=taps,
                        embeddings=x,
                        rope_ids=ids,
                        num_global=num_global,
                        frames_per_chunk=chunk,
                        tokens_per_frame=tpf,
                        num_noised_frames=frames,
                        num_clean_frames=n_clean_frames,
                        dead_noised_rows=dead_rows,
                    ),
                )
            )
        return results


class DecoderTower(nn.Module):
    """The decoder tower at full latent resolution, modulated per token by the encoder output."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        dim = config.dim
        self.config = config
        self.patch_size = (config.decoder_patch[0], config.decoder_patch[1])
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, dim))
        self.t_embedding = TimestepEmbedding(config.timestep_dim)
        self.t_proj = nn.ModuleDict({VIDEO: nn.Linear(config.timestep_dim, 2 * dim)})
        self.input_projections = nn.ModuleDict(
            {VIDEO: VideoInputProjection(config.decoder_channels, dim)}
        )
        self.output_projections = nn.ModuleDict(
            {VIDEO: DecoderOutputProjection(dim, config.decoder_channels)}
        )
        self.core = _core(
            config,
            depth=config.decoder_depth,
            num_dense=len(config.decoder_dense_blocks),
            mod_dim=dim,
        )
        # (whole-window T, device) of the live windows met (idea 170): the router splits warmup settles
        self.dead_context_route_sizes: set[tuple[int, torch.device]] = set()
        # idea 232 (PRAXIS_DECODER_PAIR_OUTPROJ): geometries (span rows, C, dtype, device) met / proven
        # bitwise at warmup (True) or refuted (False); served calls read the dict on the host only
        self.pair_outproj_pending: set[tuple] = set()
        self.pair_outproj_proven: dict[tuple, bool] = {}
        self.pair_outproj_calls = 0

    @staticmethod
    def _pair_outproj_key(span_rows: int, out: Tensor) -> tuple:
        return (int(span_rows), int(out.shape[-1]), out.dtype, out.device)

    def _pair_outproj_main(self, outs: list[Tensor], dead: int) -> list[Tensor]:
        """Main's per-pass output stage of _live_many (zero-padded whole-span buffer, dead velocity zeroed)."""
        vids = []
        for out in outs:
            if self.config.decoder_zero_add:
                out = out + 0.0
            buf = out.new_empty(1, dead + out.size(1), out.shape[-1])
            buf[:, :dead].zero_()
            buf[:, dead:].copy_(out)
            v = self.output_projections[VIDEO](buf)
            v[:, :dead].zero_()
            vids.append(v)
        return vids

    def _pair_outproj_stacked(self, outs: list[Tensor], dead: int) -> list[Tensor]:
        """Idea 232: the pair's live rows (live == dead) stacked [guided | unguided] are the whole span's row
        count, so one norm + GEMM at main's M; the +0.0 is written straight into the stack. Each pass's velocity
        is its whole-span [1, dead + live, c_out] with the dead rows zero, as main's."""
        live = outs[0].size(1)
        stack = outs[0].new_empty(1, 2 * live, outs[0].shape[-1])
        for j, out in enumerate(outs):
            dst = stack.narrow(1, j * live, live)
            if self.config.decoder_zero_add:
                torch.add(out, 0.0, out=dst)   # the same bf16 add as main's out + 0.0
            else:
                dst.copy_(out)
        y = self.output_projections[VIDEO](stack)
        vids = []
        for j in range(len(outs)):
            v = y.new_empty(1, dead + live, y.shape[-1])
            v[:, :dead].zero_()
            v[:, dead:].copy_(y.narrow(1, j * live, live))
            vids.append(v)
        return vids

    @torch.no_grad()
    def prove_pair_outproj(self, log=print) -> None:
        """Model warmup only (host-syncing): for each geometry a live decoder pair met, main's per-pass output
        stage vs the stacked one on seeded inputs (3 sets + -0.0 / large / tiny values), with the real weights,
        on the current stream; torch.equal on both passes' velocities, else main's path stays (logged)."""
        for key in sorted(self.pair_outproj_pending - set(self.pair_outproj_proven), key=lambda k: k[0]):
            span, c, dtype, device = key
            live = span // 2
            ok = True
            for seed in range(4):
                g = torch.Generator(device=device).manual_seed(232 + seed)
                res = torch.randn(2, live + 3, c, device=device, generator=g).to(dtype)
                if seed == 3:
                    res[0, 3:67] = -0.0
                    res[1, 8, :17] = -0.0
                    res[0, 103] *= 3e4
                    res[1, 203] *= 1e-30
                    res[0, 303, ::7] = 6e4
                outs = [res[j:j + 1].narrow(1, 3, live) for j in range(2)]
                ref = self._pair_outproj_main(outs, span - live)
                new = self._pair_outproj_stacked(outs, span - live)
                ok &= all(torch.equal(a, b) for a, b in zip(ref, new))
            torch.cuda.synchronize(device) if device.type == "cuda" else None
            self.pair_outproj_proven[key] = bool(ok)
            log(f"praxis: PRAXIS_DECODER_PAIR_OUTPROJ span rows {span} C {c} {dtype}: "
                f"{'proven bitwise, served stacked' if ok else 'NOT bitwise: main path'}", flush=True)
        self.pair_outproj_pending.clear()

    def settle_dead_context_routes(self, log=print) -> None:
        """Resolve (host-syncing: model warmup only) the router's split of every whole window a live decoder
        window met, so served calls never fall back to the whole window for a pending probe."""
        from ..ops.moe import cublas_ksplit
        for full, device in sorted(self.dead_context_route_sizes, key=lambda t: t[0]):
            ks = cublas_ksplit(full, self.config.dim, device, wait=True)
            log(f"praxis: PRAXIS_SKIP_DEAD_CONTEXT decoder route size T={full} split {ks}"
                f"{'' if isinstance(ks, int) else ' (unresolved: those windows run whole)'}", flush=True)

    def forward(self, *, noised: Tensor, cond: Tensor, timesteps: Tensor) -> Tensor:
        """Velocity ``[1, C, K * F, h, w]`` of the K noised chunks.

        Args:
            noised: ``[1, C, K * F, h, w]`` noised latents at the encoder resolution.
            cond: ``[1, K * F, h, w, dim]`` encoder conditioning tokens.
            timesteps: ``[1, K]`` flow time of each chunk, in the model dtype.
        """
        return self.forward_many(noised=noised, conds=[cond], timesteps=timesteps)[0]

    def forward_many(self, *, noised: Tensor, conds: list[Tensor], timesteps: Tensor) -> list[Tensor]:
        """:meth:`forward` of one noised window under several encoder conditionings, in lockstep
        (``Transformer.forward_many``); the decoder input does not depend on the conditioning."""
        num_chunks = int(timesteps.shape[1])
        tok = self.input_projections[VIDEO](unpatch(noised, self.patch_size))
        shape = tok.shape
        _, frames, height, width, _ = shape
        chunk = frames // num_chunks
        tpf = height * width
        shift, scale = self.t_proj[VIDEO](self.t_embedding(timesteps)).chunk(2, dim=-1)
        dead_frames = self._dead_frames(num_chunks=num_chunks, chunk=chunk, frames=frames, tpf=tpf,
                                        device=tok.device)
        if dead_frames:
            return self._live_many(tok, conds, shift, scale, num_chunks=num_chunks, chunk=chunk,
                                   dead_frames=dead_frames)
        flat = ops.call(
            "praxis.modulate_rows",
            tok.flatten(1, -2),
            shift[:, :num_chunks],
            scale[:, :num_chunks],
            chunk * tpf,
        )
        n_reg = self.registers.size(1)
        x = torch.cat([self.registers, flat], dim=1)
        rope_ids = decoder_positions(
            num_registers=n_reg, frames=frames, height=height, width=width, device=x.device
        )
        layout = WindowLayout(
            num_global=n_reg, frames=frames, tokens_per_frame=tpf, chunk_frames=chunk
        )
        if len(conds) == 1:
            outs = [
                self.core(
                    x,
                    rope_ids=rope_ids,
                    layout=layout,
                    cond=conds[0],
                    cond_registers=n_reg,
                    cond_patch=self.patch_size,
                )[0]
            ]
        else:
            ran = self.core.forward_many(
                [x] * len(conds),
                rope_ids=[rope_ids] * len(conds),
                layouts=[layout] * len(conds),
                conds=conds,
                cond_registers=n_reg,
                cond_patch=self.patch_size,
            )
            outs = [out for out, _ in ran]
        videos = []
        for out in outs:
            out = out.narrow(1, n_reg, flat.size(1))
            if self.config.decoder_zero_add:
                out = out + 0.0   # only these rows are read: exact
            v = self.output_projections[VIDEO](out)
            videos.append(patch(v.view(*shape[:-1], -1).movedim(-1, 1), self.patch_size))
        return videos

    def _dead_frames(self, *, num_chunks: int, chunk: int, frames: int, tpf: int, device: torch.device) -> int:
        """The noised frames the decoder leaves out of this window (idea 170, stage A; PRAXIS_SKIP_DEAD_CONTEXT,
        read per call): the K - 1 context chunks' (K > 1), when every op of the live window has its proven served
        implementation (layers.DEAD_CONTEXT_SERVED_OPS; the reference ops and traces run the whole window) and
        the router's split of the whole window is resolved (its probe, started here without a host sync when
        new, lands while this call runs the whole window); else 0. Host-side shapes only.

        Why they are dead: the decoder reads ``[registers | noised chunks]`` with no clean frames, so a register
        query reads only registers and a chunk's query only the registers and its own chunk; no register or
        chunk K-1 row reads a key of chunks 0..K-2 in any block. Their velocity feeds only their own latent
        rows, which the sampler drops (it serves the last chunk's latent and decodes the video from the clean
        context plus that), the encoder's live window leaves out (or, whole, reads only from those rows' own
        noised queries), and the action expert never reads (it reads the encoder's taps)."""
        if num_chunks < 2 or not bool(praxis_settings.PRAXIS_SKIP_DEAD_CONTEXT) or not (
                DEAD_CONTEXT_ANY_OPS[0] or rows_ops_served(DEAD_CONTEXT_SERVED_OPS)):
            return 0
        cfg = self.config
        if (ops.selected("praxis.moe_route") == "fused" and device.type == "cuda"
                and ops.selected("praxis.moe_experts") in ("flashinfer", "triton", "cuda")
                and cfg.num_routed_experts == 128 and cfg.top_k == 8 and cfg.dim % 32 == 0):
            # the fused router (moe.route_fused_applies): its rows' bits follow the whole set's cuBLAS split
            full = int(self.registers.size(1)) + frames * tpf
            self.dead_context_route_sizes.add((full, device))   # model.warmup settles these splits (host-side)
            if not rows_route_ready([full], cfg.dim, device, probe=True):
                return 0
        return (num_chunks - 1) * chunk

    def _live_many(self, tok: Tensor, conds: list[Tensor], shift: Tensor, scale: Tensor, *, num_chunks: int,
                   chunk: int, dead_frames: int) -> list[Tensor]:
        """:meth:`forward_many` over the live window ``[registers | frames dead_frames..]`` (idea 170). The input
        projection runs over the whole window (its GEMM at the whole window's rows) and its live rows are
        modulated with their chunks' timestep rows; the rows keep their whole-window rotary positions; the
        layout numbers its chunks from ``dead_frames // chunk`` (Transformer.forward_many / forward_batched then
        issue the attention gate GEMM and the router's split at the whole window's row count); each
        conditioning is narrowed to its live frames. The output projection runs at the whole noised span's row
        count (zero rows in front of the live ones), and the dead frames' velocity is zero."""
        shape = tok.shape
        _, frames, height, width, _ = shape
        tpf = height * width
        n_reg = int(self.registers.size(1))
        c0 = dead_frames // chunk
        live = frames - dead_frames
        dead = dead_frames * tpf
        rows = tok.flatten(1, -2).narrow(1, dead, live * tpf)
        flat = ops.call("praxis.modulate_rows", rows, shift[:, c0:num_chunks], scale[:, c0:num_chunks], chunk * tpf)
        x = torch.cat([self.registers, flat], dim=1)
        rope_ids = decoder_positions_live(num_registers=n_reg, frames=frames, height=height, width=width,
                                          dead_frames=dead_frames, device=x.device)
        layout = WindowLayout(num_global=n_reg, frames=live, tokens_per_frame=tpf, chunk_frames=chunk,
                              first_chunk=c0)
        live_conds = [c.narrow(1, dead_frames, live) for c in conds]
        n = len(live_conds)
        ran = self.core.forward_many([x] * n, rope_ids=[rope_ids] * n, layouts=[layout] * n, conds=live_conds,
                                     cond_registers=n_reg, cond_patch=self.patch_size)
        outs = [out.narrow(1, n_reg, live * tpf) for out, _ in ran]
        if (len(outs) == 2 and 2 * live == frames and bool(praxis_settings.PRAXIS_DECODER_PAIR_OUTPROJ)):
            key = self._pair_outproj_key(frames * tpf, outs[0])
            ok = self.pair_outproj_proven.get(key)
            if ok:
                self.pair_outproj_calls += 1
                return [patch(v.view(*shape[:-1], -1).movedim(-1, 1), self.patch_size)
                        for v in self._pair_outproj_stacked(outs, dead)]
            if ok is None:
                self.pair_outproj_pending.add(key)   # model.warmup proves it (host-side); main's path until then
        videos = []
        for out in outs:
            if self.config.decoder_zero_add:
                out = out + 0.0   # only these rows are read: exact
            buf = out.new_empty(1, frames * tpf, out.shape[-1])
            buf[:, :dead].zero_()
            buf[:, dead:].copy_(out)
            v = self.output_projections[VIDEO](buf)
            v[:, :dead].zero_()   # the dead frames' velocity (no returned output reads it)
            videos.append(patch(v.view(*shape[:-1], -1).movedim(-1, 1), self.patch_size))
        return videos


class PraxisBackbone(nn.Module):
    """The two towers of the video backbone; the checkpoint keys start with ``backbone.``."""

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        self.encoder = EncoderTower(config)
        self.decoder = DecoderTower(config)
