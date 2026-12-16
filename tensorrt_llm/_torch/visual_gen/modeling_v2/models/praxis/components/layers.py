# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from TensorRT-LLM PR #24083, itself adapted from runwayml/praxis-1-oss via
# sgl-project/sglang PR 49872 (Apache-2.0).
"""Backbone layers of Praxis-1: zero-centred norms, gated attention, dense and MoE feed-forwards.

Parameter names are the checkpoint key suffixes, so a checkpoint loads with ``strict=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..runtime import ops
from ..runtime import settings as praxis_settings

from ..ops import dense_linear as _dense_linear  # noqa: F401  (registers praxis.dense_linear)
from ..ops import norms as _norms  # noqa: F401  (registers praxis.block_rms_norm)
from ..ops import window_attention as _window_attention  # noqa: F401  (registers praxis.window_attention)
from ..ops.window_attention import _side_stream
from ..ops.modulate import modulate  # noqa: F401  (registers praxis.modulate_rows / decoder_block_modulation)
from ..ops.moe import moe_feed_forward, moe_feed_forward_many
from ..ops.rope import RotaryTable, apply_rope  # noqa: F401  (registers praxis.qk_rope_norm)
from ..ops.window_layout import WindowLayout

FlexBackend = str  # the checkpoint's attention backend name; the served op implementation decides


class Fp32RMSNorm(nn.Module):
    """Zero-centred RMSNorm (scale ``1 + weight``) that computes in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        weight = 1 + self.weight.float()
        out = F.rms_norm(x.float(), self.normalized_shape, weight=weight, eps=self.eps)
        return out.to(x.dtype)


class ZeroCenteredRMSNorm(nn.Module):
    """Zero-centred RMSNorm in the dtype of the input."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (self.dim,), weight=1 + self.weight, eps=self.eps)


class QKVProjection(nn.Module):
    """Separate bias-free q, k and v projections of the backbone attention."""

    def __init__(self, dim: int, head_dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.q_weight = nn.Parameter(torch.empty(num_heads * head_dim, dim))
        self.k_weight = nn.Parameter(torch.empty(num_kv_heads * head_dim, dim))
        self.v_weight = nn.Parameter(torch.empty(num_kv_heads * head_dim, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # praxis.dense_linear is F.linear (its served impl bitwise so)
        return (
            ops.call("praxis.dense_linear", x, self.q_weight),
            ops.call("praxis.dense_linear", x, self.k_weight),
            ops.call("praxis.dense_linear", x, self.v_weight),
        )


class GatedAttention(nn.Module):
    """Grouped-query attention over a chunk-causal window with a sigmoid gate per head.

    The order is project, rotate q and k, RMS-normalize q and k per head, attend, gate, project out.
    """

    def __init__(
        self, *, dim: int, head_dim: int, num_kv_heads: int, flex_backend: FlexBackend
    ) -> None:
        super().__init__()
        self.flex_backend = flex_backend
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.in_proj = QKVProjection(dim, head_dim, self.num_heads, num_kv_heads)
        self.gate_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.q_norm = Fp32RMSNorm(head_dim)
        self.k_norm = Fp32RMSNorm(head_dim)
        self.out_proj = nn.Linear(self.num_heads * head_dim, dim)

    def project(self, x: Tensor, *, rope: Tensor, layout: WindowLayout | None = None,
                gate_rows: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The attention's inputs of ``x`` ``[B, N, C]``: rotated and normalized q, k, the head view
        of v, and the gate logits. When the served window attention sends ``layout`` to FlashInfer
        FA2 (metadata only), k comes back as the head view of token-major storage, sharing v's
        strides, so FA2 reads both without a copy (idea 100); the values are the same.

        ``gate_rows`` > N (the encoder's live window, idea 148: the whole window's row count): the gate
        GEMM runs at that row count (:func:`linear_at_rows`), where cuBLAS picks the whole window's
        kernel (at the live count it picks another: experiments/czeo/stageb_gemm_probe.py)."""
        b, s, _ = x.shape
        q, k, v = self.in_proj(x)
        if gate_rows > s:
            gate_logits = linear_at_rows(x, self.gate_proj.weight, gate_rows)
        else:
            gate_logits = self.gate_proj(x)
        hkv = k.shape[-1] // self.head_dim
        tm = layout is not None and _window_attention.fa2_wants_token_major_kv(
            layout, b, self.num_heads, hkv, self.head_dim, x.dtype, x.device)
        if tm:
            q, k = ops.call("praxis.qk_rope_norm", q, k, rope, self.q_norm.weight, self.k_norm.weight,
                            self.q_norm.eps, self.num_heads, hkv, self.head_dim, k_token_major=True)
        else:
            q, k = ops.call("praxis.qk_rope_norm", q, k, rope, self.q_norm.weight, self.k_norm.weight,
                            self.q_norm.eps, self.num_heads, hkv, self.head_dim)
        return q, k, v.reshape(b, s, -1, self.head_dim).permute(0, 2, 1, 3), gate_logits

    def finish(self, out: Tensor, gate_logits: Tensor) -> Tensor:
        """Gate the attention output and project it out."""
        return self._out(ops.call("praxis.attn_gate_merge", out, gate_logits))

    def _out(self, merged: Tensor) -> Tensor:
        """out_proj (weight + bias) as praxis.dense_linear: the module's F.linear."""
        return ops.call("praxis.dense_linear", merged, self.out_proj.weight, self.out_proj.bias)

    @staticmethod
    def _gated(name: str) -> bool:
        """Attention and gate merge as the one op ``name`` (idea 182, PRAXIS_SK_GATE_EPILOGUE; its served impl
        gates the stream-K encoder windows' stores and runs main's two ops on every other window). Host only."""
        return bool(getattr(praxis_settings, "PRAXIS_SK_GATE_EPILOGUE", False)) and ops.selected(name) != "reference"

    def forward(self, x: Tensor, *, rope: Tensor, layout: WindowLayout) -> Tensor:
        """Attend over ``x`` ``[B, N, C]`` with the rotary table ``[B, N, D // 2, 2]``."""
        q, k, v, gate_logits = self.project(x, rope=rope, layout=layout, gate_rows=layout.full_tokens)
        if self._gated("praxis.window_attention_gated"):
            return self._out(ops.call("praxis.window_attention_gated", q, k, v, layout, gate_logits))
        out = ops.call("praxis.window_attention", q, k, v, layout)
        return self.finish(out, gate_logits)

    def forward_many(self, xs: Sequence[Tensor], *, ropes: Sequence[Tensor],
                     layouts: Sequence[WindowLayout], caches: Sequence[RowCache] | None = None,
                     index: int = 0) -> list[Tensor]:
        """:meth:`forward` of several sequences: every sequence's projections, then their window
        attention in one praxis.window_attention_many call, then every sequence's gate and out_proj.
        Independent ops reordered only, so each output equals its own :meth:`forward` bitwise.

        ``caches`` (one :class:`RowCache` per sequence, block ``index``): empty, each keeps its k and v
        outside its rows (v head-major, the same values the attention reads); filled, ``xs`` / ``ropes``
        are each sequence's rows only (:meth:`_rows_many`)."""
        if caches is not None and caches[0].filled:
            return self._rows_many(xs, ropes=ropes, layouts=layouts, caches=caches, index=index)
        if caches is None:
            pre = [self.project(x, rope=rope, layout=lay, gate_rows=lay.full_tokens)
                   for x, rope, lay in zip(xs, ropes, layouts)]
        else:
            pre = [self.project(x, rope=rope, gate_rows=lay.full_tokens) for x, rope, lay in zip(xs, ropes, layouts)]
            pre = [(q, k, cache.keep_kv(index, k, v), g) for (q, k, v, g), cache in zip(pre, caches)]
        if self._gated("praxis.window_attention_many_gated"):
            merged = ops.call("praxis.window_attention_many_gated", [p[0] for p in pre], [p[1] for p in pre],
                              [p[2] for p in pre], list(layouts), [p[3] for p in pre])
            return [self._out(m) for m in merged]
        outs = ops.call("praxis.window_attention_many", [p[0] for p in pre], [p[1] for p in pre],
                        [p[2] for p in pre], list(layouts))
        return [self.finish(out, p[3]) for out, p in zip(outs, pre)]

    def forward_cached(self, x: Tensor, *, rope: Tensor, layout: WindowLayout, cache: RowCache,
                       index: int) -> Tensor:
        """:meth:`forward` of one pass with its :class:`RowCache` (block ``index``), on the current
        stream (TransformerBlock.forward_many's pair_streams path runs each pass's on its own stream):
        empty, the whole window as :meth:`forward` and k / v kept outside the span; filled, ``x`` /
        ``rope`` are the span's rows, attending over the kept k / v with the span's fresh ones
        (praxis.window_attention_rows), row for row the whole window's bits."""
        if cache.filled:
            q, k, v, gate_logits = self.project_rows(x, rope=rope, cache=cache)
            k_win, v_win = cache.window_kv(index, k, v)
            if self._gated("praxis.window_attention_rows_gated"):
                return self._out(ops.call("praxis.window_attention_rows_gated", q, k_win, v_win, layout, cache.start,
                                          gate_logits))
            out = ops.call("praxis.window_attention_rows", q, k_win, v_win, layout, cache.start)
            return self.finish(out, gate_logits)
        q, k, v, gate_logits = self.project(x, rope=rope, gate_rows=layout.full_tokens)
        v = cache.keep_kv(index, k, v)
        if self._gated("praxis.window_attention_gated"):
            return self._out(ops.call("praxis.window_attention_gated", q, k, v, layout, gate_logits))
        out = ops.call("praxis.window_attention", q, k, v, layout)
        return self.finish(out, gate_logits)

    def forward_live(self, x: Tensor, *, rope: Tensor, layout: WindowLayout, start: int, rows: int,
                     cache: RowCache | None = None, index: int = 0) -> Tensor:
        """:meth:`forward` of the whole window ``x`` whose output is read only on rows ``[start, start + rows)``
        (idea 212, PRAXIS_ENCODER_LAST_BLOCK_LIVE: the encoder's last block in a pass whose expert does not run):
        q / k / v / gate as the whole window's (an empty ``cache`` keeps k / v outside its span as
        :meth:`forward_cached` does), then only those rows' queries attend over the whole window's k / v
        (praxis.window_attention_rows, the row-cached step's op at this layout and start: row for row the whole
        window's bits), gate and out_proj at those rows. Returns ``[1, rows, C]``."""
        q, k, v, gate_logits = self.project(x, rope=rope, gate_rows=layout.full_tokens)
        if cache is not None:
            v = cache.keep_kv(index, k, v)
        if (bool(getattr(praxis_settings, "PRAXIS_ROW_CACHE_BY_REF", False))
                and ops.selected("praxis.window_attention_rows_gated") == "sk"
                and self._gated("praxis.window_attention_rows_gated")):
            # idea 158 (c): the stream-K gated store reads any token / head strides, so its views as they are
            q_rows, g_rows = q.narrow(2, start, rows), gate_logits.narrow(1, start, rows)
            if _window_attention.sk_rows_gate_serves(q_rows, k, v, layout, start, g_rows):
                return self._out(ops.call("praxis.window_attention_rows_gated", q_rows, k, v, layout, start, g_rows))
        k, v = k.contiguous(), v.contiguous()
        q = q.narrow(2, start, rows).contiguous()
        gate_logits = gate_logits.narrow(1, start, rows)
        if self._gated("praxis.window_attention_rows_gated"):
            return self._out(ops.call("praxis.window_attention_rows_gated", q, k, v, layout, start, gate_logits))
        out = ops.call("praxis.window_attention_rows", q, k, v, layout, start)
        return self.finish(out, gate_logits)

    def project_rows(self, x: Tensor, *, rope: Tensor, cache: RowCache) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """:meth:`project` of a window's rows ``x`` ``[1, R, C]`` (the cache's span) with their rotary rows:
        q at R rows; k, v and the gate on the cache's whole-window buffer (the rows written in, zeros
        elsewhere) and narrowed to the rows, because cuBLAS picks another kernel for those GEMMs at R
        rows (experiments/czeo/rows_count_check.py: k / v at 1092 vs 1279, the gate at 2184 vs 3463).
        PRAXIS_ROWS_GEMM_PINNED (idea 176): each of those GEMMs with a warmup-proven pin runs at R rows
        with the padded call's bits (dense_linear.rows_linear); the buffer is filled only for the others."""
        b, s, _ = x.shape
        n, start = cache.num_tokens, cache.start
        q = ops.call("praxis.dense_linear", x, self.in_proj.q_weight)
        k = _dense_linear.rows_linear(x, self.in_proj.k_weight, n, start, "dense")
        v = _dense_linear.rows_linear(x, self.in_proj.v_weight, n, start, "dense")
        gate_logits = _dense_linear.rows_linear(x, self.gate_proj.weight, n, start, "linear")
        if k is None or v is None or gate_logits is None:
            whole = cache.whole(x)
            if k is None:
                k = ops.call("praxis.dense_linear", whole, self.in_proj.k_weight).narrow(1, start, s)
            if v is None:
                v = ops.call("praxis.dense_linear", whole, self.in_proj.v_weight).narrow(1, start, s)
            if gate_logits is None:
                gate_logits = self.gate_proj(whole).narrow(1, start, s)
        q, k = ops.call("praxis.qk_rope_norm", q, k, rope, self.q_norm.weight, self.k_norm.weight,
                        self.q_norm.eps, self.num_heads, k.shape[-1] // self.head_dim, self.head_dim)
        return q, k, v.reshape(b, s, -1, self.head_dim).permute(0, 2, 1, 3), gate_logits

    def _rows_many(self, xs: Sequence[Tensor], *, ropes: Sequence[Tensor], layouts: Sequence[WindowLayout],
                   caches: Sequence[RowCache], index: int) -> list[Tensor]:
        """:meth:`forward_many` of each sequence's span rows: their q against the whole window's k / v
        (the kept rows outside the span, the span's fresh ones) in one praxis.window_attention_rows_many
        call; row for row the whole window's call."""
        pre = []
        for x, rope, cache in zip(xs, ropes, caches):
            q, k, v, g = self.project_rows(x, rope=rope, cache=cache)
            k_win, v_win = cache.window_kv(index, k, v)
            pre.append((q, k_win, v_win, g))
        if self._gated("praxis.window_attention_rows_many_gated"):
            merged = ops.call("praxis.window_attention_rows_many_gated", [p[0] for p in pre], [p[1] for p in pre],
                              [p[2] for p in pre], list(layouts), [c.start for c in caches], [p[3] for p in pre])
            return [self._out(m) for m in merged]
        outs = ops.call("praxis.window_attention_rows_many", [p[0] for p in pre], [p[1] for p in pre],
                        [p[2] for p in pre], list(layouts), [c.start for c in caches])
        return [self.finish(out, p[3]) for out, p in zip(outs, pre)]

    def forward_batched(self, x: Tensor, *, rope: Tensor, layout: WindowLayout) -> Tensor:
        """:meth:`forward` of ``B`` sequences ``x`` ``[B, N, C]`` that share the rotary table ``rope``
        ``[1, N, D // 2, 2]`` and the window ``layout``: the q / k / v and out projections as one GEMM
        each over all ``B * N`` rows, q / k rope + norm as one launch; the attention per sequence on
        ``[b:b + 1]`` views (contiguous q / k; the served cuDNN path sees B = 1, as in :meth:`forward`).
        The 24-wide gate GEMM stays per sequence (at ``B * N`` rows cuBLAS sums it in another order),
        written into one ``[B, N, H]`` buffer. Row ``b`` equals :meth:`forward` of ``x[b:b + 1]``
        bitwise."""
        b, s, _ = x.shape
        q, k, v = self.in_proj(x)
        gw = self.gate_proj.weight
        gate_logits = x.new_empty(b, s, gw.shape[0])
        for i in range(b):
            # (the decoder's live window, idea 170: at its 4372 rows this mm gives the whole window's 8740-row
            # bits, experiments/czeo/stagea_live_rows.py, so it needs no row-count pin)
            torch.mm(x[i], gw.t(), out=gate_logits[i])   # F.linear of [1, N, C] is this mm
        q, k = ops.call("praxis.qk_rope_norm", q, k, rope, self.q_norm.weight, self.k_norm.weight,
                        self.q_norm.eps, self.num_heads, k.shape[-1] // self.head_dim, self.head_dim)
        vh = v.reshape(b, s, -1, self.head_dim).permute(0, 2, 1, 3)
        merged = x.new_empty(b, s, self.num_heads * self.head_dim)
        if _batched_window_supported(q, k, vh, layout):
            # one chunk, no clean frames (the decoder at N 4372): the served cuDNN path's two SDPA
            # calls over the whole [B, ...] batch, then one gate merge; per element the same kernels
            # on the same inputs as the per-pass calls (idea 105)
            out = ops.call("praxis.window_attention", q, k, vh, layout)
            ops.call("praxis.attn_gate_merge", out, gate_logits, out=merged)
            return self._out(merged)
        for i in range(b):
            out = ops.call("praxis.window_attention", q[i:i + 1], k[i:i + 1], vh[i:i + 1], layout)
            ops.call("praxis.attn_gate_merge", out, gate_logits[i:i + 1], out=merged[i:i + 1])
        return self._out(merged)


def linear_at_rows(x: Tensor, weight: Tensor, rows: int, bias: Tensor | None = None) -> Tensor:
    """``F.linear(x, weight, bias)`` of ``x`` ``[1, R, C]`` issued as one GEMM over ``rows`` (> R) rows: x
    copied into the first R rows of a ``[1, rows, C]`` buffer (zeros after), the output narrowed back to
    R rows. GEMM rows are independent and cuBLAS picks its kernel by shape, so the R rows get the bits of
    a ``rows``-row call (the encoder's live window, idea 148: the whole window's count).
    PRAXIS_ROWS_GEMM_PINNED (idea 176): with a warmup-proven pin, the GEMM at R rows with those bits."""
    if bias is None:
        out = _dense_linear.rows_linear(x, weight, rows, 0, "linear")
        if out is not None:
            return out
    s = x.shape[1]
    buf = x.new_empty(1, rows, x.shape[-1])
    buf[:, :s].copy_(x)
    buf[:, s:].zero_()
    return F.linear(buf, weight, bias).narrow(1, 0, s)


def _batched_window_supported(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> bool:
    """The batched decoder pair's attention as one ``[B, ...]`` praxis.window_attention call: only
    on the served cuDNN path (fa2 / cudnn selected) for one chunk without clean frames, where that
    path is two SDPA calls on the whole batch (B = 2 picks the same cuDNN kernels per element as
    B = 1, bitwise per row). Any other layout or implementation keeps the per-pass calls.
    Metadata and the op selection only (no tensor values, no host sync)."""
    if q.shape[0] < 2 or layout.num_chunks != 1 or layout.num_clean_frames != 0:
        return False
    if ops.selected("praxis.window_attention") not in ("fa2", "cudnn"):
        return False
    return _window_attention.dense_supported(q, k, v, layout)


@ops.op("praxis.attn_gate_merge")
def attn_gate_merge_ref(attn: Tensor, gate_logits: Tensor, out: Tensor | None = None) -> Tensor:
    """GatedAttention's gate: ``attn`` ``[B, H, N, D]`` times ``sigmoid(gate_logits)`` ``[B, N, H]`` per head,
    back to token-major ``[B, N, H * D]`` for out_proj; written into ``out`` when given."""
    b, _, s, _ = attn.shape
    gate = gate_logits.sigmoid().permute(0, 2, 1).reshape(b, -1, s, 1)
    merged = (attn * gate).permute(0, 2, 1, 3).reshape(b, s, -1)
    if out is None:
        return merged
    return out.copy_(merged)


class SwiGLUProjection(nn.Module):
    """The two bias-free input projections of a SwiGLU: ``a`` (activated) and ``b``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.a_weight = nn.Parameter(torch.empty(hidden, dim))
        self.b_weight = nn.Parameter(torch.empty(hidden, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return F.linear(x, self.a_weight), F.linear(x, self.b_weight)


class SwiGLU(nn.Module):
    """``silu(a(x)) * b(x)``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.linear = SwiGLUProjection(dim, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return ops.call("praxis.dense_swiglu", x, self.linear.a_weight, self.linear.b_weight)


@ops.op("praxis.dense_swiglu")
def dense_swiglu_ref(x: Tensor, a_weight: Tensor, b_weight: Tensor) -> Tensor:
    """The dense SwiGLU ``silu(x a^T) * (x b^T)``."""
    return F.silu(F.linear(x, a_weight)) * F.linear(x, b_weight)


class SwiGLUFeedForward(nn.Sequential):
    """Dense feed-forward: ``[0]`` is the SwiGLU, ``[1]`` projects out."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__(SwiGLU(dim, hidden), nn.Linear(hidden, dim, bias=False))

    def forward(self, x: Tensor) -> Tensor:
        # nn.Sequential's [1](self[0](x)), the down projection as praxis.dense_linear (F.linear)
        return ops.call("praxis.dense_linear", self[0](x), self[1].weight)


class RoutedExperts(nn.Module):
    """Expert banks in the served layout (ops.moe.pack_banks): fc1 ``[E, 2H, C]`` (up rows, then gate
    rows), fc2 ``[E, C, H]``. The checkpoint's ``gate_up_weight`` / ``down_weight`` map onto them in
    checkpoint.to_model_state."""

    def __init__(self, num_experts: int, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Parameter(torch.empty(num_experts, 2 * hidden, dim))
        self.fc2 = nn.Parameter(torch.empty(num_experts, dim, hidden))


class SharedExpert(nn.Module):
    """The always-on expert, a dense SwiGLU with packed gate|up ``[C, 2H]`` and down ``[H, C]``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_up = nn.Parameter(torch.empty(dim, 2 * hidden))
        self.down = nn.Parameter(torch.empty(hidden, dim))


class MoEFeedForward(nn.Module):
    """One shared expert plus the top ``top_k`` of ``num_experts`` routed experts.

    The routing bias ``expert_bias`` is a float32 buffer that keeps its dtype under module casts.
    """

    def __init__(
        self,
        *,
        dim: int,
        hidden: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.routed = RoutedExperts(num_experts, dim, hidden)
        self.shared = SharedExpert(dim, hidden)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> nn.Module:
        bias = self.expert_bias
        super()._apply(fn, recurse)
        applied = self.expert_bias
        if applied.dtype != bias.dtype:
            # A module dtype cast must not round the routing bias: move the original instead.
            self.expert_bias = (
                torch.empty_like(bias, device=applied.device)
                if bias.is_meta
                else bias.to(applied.device)
            )
        return self

    def prepare_experts(self) -> None:
        """Lay the routed banks out for the selected ``praxis.moe_experts``; run once after the weights load.

        Every implementation but "trtllm_gen" reads the served layout the loader writes (``routed.fc1``
        ``[E, 2H, C]``, up rows then gate rows; ``routed.fc2`` ``[E, C, H]``). "trtllm_gen" (SM100 / SM103)
        reads its runner's layout, which replaces the served one here, one expert at a time.
        """
        if self.impl != "trtllm_gen" or getattr(self.routed, "layout", "served") == "trtllm_gen":
            return
        from ..ops.moe import repack_for_trtllm_gen

        gemm1, gemm2 = repack_for_trtllm_gen(self.routed.fc1.data, self.routed.fc2.data)
        self.routed.fc1.data, self.routed.fc2.data = gemm1, gemm2
        self.routed.layout = "trtllm_gen"

    @property
    def impl(self) -> str:
        """The selected ``praxis.moe_experts`` implementation."""
        return ops.selected("praxis.moe_experts")

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        out = moe_feed_forward(
            x.reshape(-1, shape[-1]),
            router_weight=self.router.weight,
            expert_bias=self.expert_bias,
            fc1=self.routed.fc1,
            fc2=self.routed.fc2,
            shared_gate_up=self.shared.gate_up,
            shared_down=self.shared.down,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return out.reshape(shape)

    def forward_many(self, tokens: Tensor, sizes: Sequence[int], skip: Tensor | None = None,
                     flat: bool = False, route_sizes: Sequence[int] | None = None) -> list[Tensor] | Tensor:
        """:meth:`forward` of the token sets ``tokens [sum(sizes), C]`` (consecutive rows, one set per
        size): ``[T_i, C]`` each, the routed experts in one call over all of them; with ``skip``
        ``[sum(sizes), C]``, skip + forward per set (the block's residual add). ``flat``: the one
        ``[sum(sizes), C]`` output buffer instead of its per-set split. ``route_sizes``: set i is rows
        of a set of route_sizes[i] tokens, routed with that set's router split (row for row its
        routing; moe_feed_forward_many)."""
        return moe_feed_forward_many(
            tokens,
            sizes,
            router_weight=self.router.weight,
            expert_bias=self.expert_bias,
            fc1=self.routed.fc1,
            fc2=self.routed.fc2,
            shared_gate_up=self.shared.gate_up,
            shared_down=self.shared.down,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            skip=skip,
            flat=flat,
            route_sizes=route_sizes,
        )


class TransformerBlock(nn.Module):
    """Pre-norm block: ``x + attn(norm(x) * s)``, then ``x + ffn(norm(x) * s)``.

    ``s = 1 / sqrt(layer)`` is a checkpoint buffer, so it takes the model dtype.
    """

    def __init__(
        self,
        *,
        ffn: nn.Module,
        dim: int,
        head_dim: int,
        num_kv_heads: int,
        layer_index: int,
        flex_backend: FlexBackend,
    ) -> None:
        super().__init__()
        self.register_buffer("s", torch.tensor(1 / (layer_index**0.5)))
        self.ln_in = Fp32RMSNorm(dim)
        self.mha = GatedAttention(
            dim=dim, head_dim=head_dim, num_kv_heads=num_kv_heads, flex_backend=flex_backend
        )
        self.ln_out = Fp32RMSNorm(dim)
        self.ffn = ffn

    def forward(self, x: Tensor, *, rope: Tensor, layout: WindowLayout) -> Tensor:
        # praxis.block_rms_norm is ``ln(x) * s`` (ln_in / ln_out keep their parameters)
        h = ops.call("praxis.block_rms_norm", x, self.ln_in.weight, self.s, self.ln_in.eps)
        x = x + self.mha(h, rope=rope, layout=layout)
        h = ops.call("praxis.block_rms_norm", x, self.ln_out.weight, self.s, self.ln_out.eps)
        return x + self.ffn(h)

    def forward_many(
        self,
        xs: Sequence[Tensor],
        *,
        ropes: Sequence[Tensor],
        layouts: Sequence[WindowLayout],
        hs: Sequence[Tensor] | None = None,
        defer: bool = False,
        pair_streams: int = 0,
        caches: Sequence[RowCache] | None = None,
        index: int = 0,
        live: Sequence[tuple[int, int] | None] | None = None,
    ):
        """:meth:`forward` of several ``[1, N_i, C]`` sequences: each runs its own attention and
        dense GEMMs; a MoE feed-forward makes one routed-experts call over all their tokens, so it
        reads its expert banks once for all of them. The attention residuals and ln_out of all the
        sequences run in one kernel (praxis.add_block_rms_norm) into one buffer each for x and h. Each
        sequence's rows equal its own :meth:`forward` bitwise.

        ``hs``: each sequence's ln_in output, when the caller computed it (fused into the block
        entry). ``defer`` (dense feed-forward only): return ``(xs, deltas)`` without the final
        residual add, which the next block's entry fuses (the output is ``x + delta``).

        ``pair_streams`` (two CUDA sequences; PRAXIS_PAIR_STREAMS): 1 runs sequence 1's whole
        attention half (ln_in when not given, projections, qk_rope_norm, praxis.window_attention,
        gate merge, out_proj) on the side stream of praxis.window_attention_many "streams" while
        sequence 0's runs on the current stream, joined before praxis.add_block_rms_norm; 2 also
        runs a dense feed-forward's sequence 1 there. The same ops on the same inputs: bitwise.

        ``caches``: each sequence's :class:`RowCache` (this is block ``index``); filled, the sequences
        are their spans' rows (GatedAttention._rows_many / forward_cached; the router takes each whole
        set's split). With pair_streams, each pass's cached attention (GatedAttention.forward_cached)
        runs on that pass's stream.

        ``live`` (idea 212; whole windows only, no filled cache): per sequence None or ``(start, rows)``, the
        only rows of its output anything reads. Such a sequence's k / v stay the whole window's; its queries,
        gate, out_proj, residual, ln_out and feed-forward run on those rows only
        (GatedAttention.forward_live), and its output is ``[1, rows, C]``; each set's router takes its whole
        window's split (route_sizes), so every kept row has the whole window's bits."""
        if live is not None and not any(sp is not None for sp in live):
            live = None
        if live is not None and (defer or (caches is not None and caches[0].filled)):
            raise ValueError("live rows are for whole windows (no filled row cache), without defer")
        pair = pair_streams > 0 and len(xs) == 2 and xs[0].is_cuda and xs[1].device == xs[0].device
        if caches is None:
            def attend(j, h):
                return self.mha(h, rope=ropes[j], layout=layouts[j])
        else:
            def attend(j, h):
                return self.mha.forward_cached(h, rope=ropes[j], layout=layouts[j], cache=caches[j], index=index)
        if live is not None:
            whole_attend = attend

            def attend(j, h):
                if live[j] is None:
                    return whole_attend(j, h)
                return self.mha.forward_live(h, rope=ropes[j], layout=layouts[j], start=live[j][0], rows=live[j][1],
                                             cache=None if caches is None else caches[j], index=index)
        if pair:
            # pass 0's whole attention half (ln_in, q/k/v/gate GEMMs, qk_rope_norm, attention, gate
            # merge, out_proj) on the current stream, pass 1's on the side stream: the same ops on the
            # same inputs as forward_many's per-pass composition, so each output is bitwise the same
            cur = torch.cuda.current_stream(xs[0].device)
            side = _side_stream(xs[0].device)
            side.wait_stream(cur)
            h0 = hs[0] if hs is not None else ops.call("praxis.block_rms_norm", xs[0], self.ln_in.weight,
                                                       self.s, self.ln_in.eps)
            a0 = attend(0, h0)
            with torch.cuda.stream(side):
                h1 = hs[1] if hs is not None else ops.call("praxis.block_rms_norm", xs[1], self.ln_in.weight,
                                                           self.s, self.ln_in.eps)
                a1 = attend(1, h1)
            cur.wait_stream(side)
            a1.record_stream(cur)   # allocated on the side stream, read (and freed) on the current one
            attn = [a0, a1]
            del h0, h1
        else:
            if hs is None:
                hs = [ops.call("praxis.block_rms_norm", x, self.ln_in.weight, self.s, self.ln_in.eps) for x in xs]
            if live is not None:
                attn = [attend(j, h) for j, h in enumerate(hs)]
            else:
                attn = self.mha.forward_many(hs, ropes=ropes, layouts=layouts, caches=caches, index=index)
        # the router of rows of a larger set (a filled cache's span rows; a live window, idea 148; live rows,
        # idea 212) takes that whole set's split, so each row gets the whole window's routing
        route_sizes = None
        if caches is not None and caches[0].filled:
            route_sizes = [c.num_tokens for c in caches]
        elif live is not None or any(lay.first_chunk for lay in layouts):
            route_sizes = [lay.full_tokens for lay in layouts]
        if live is not None:
            # (a [1, N, C] window's rows [start, start + rows) are one contiguous view)
            xs = [x if sp is None else x.narrow(1, sp[0], sp[1]) for x, sp in zip(xs, live)]
        sizes = [int(x.size(1)) for x in xs]
        mid, hmid = ops.call("praxis.add_block_rms_norm", list(xs), attn, self.ln_out.weight, self.s,
                             self.ln_out.eps)
        del attn
        parts = list(mid.split(sizes, dim=1))
        hparts = hmid.split(sizes, dim=1)
        if isinstance(self.ffn, MoEFeedForward):
            if defer:
                raise ValueError("defer is for dense feed-forward blocks")
            # the residual add x + ffn(h) runs in the routed experts' finalize (skip): one fresh
            # [sum, C] buffer, each sequence's rows a view of it
            outs = self.ffn.forward_many(hmid[0], sizes, skip=mid[0], route_sizes=route_sizes)
            return [out.view_as(x) for x, out in zip(parts, outs)]
        if pair and pair_streams >= 2:
            # a dense feed-forward: pass 1's on the side stream too (hmid, made on the current stream,
            # stays referenced here past the join)
            side.wait_stream(cur)
            o0 = self.ffn(hparts[0])
            with torch.cuda.stream(side):
                o1 = self.ffn(hparts[1])
            cur.wait_stream(side)
            o1.record_stream(cur)
            outs = [o0, o1]
        else:
            outs = [self.ffn(hp) for hp in hparts]
        if defer:
            return parts, [out.view_as(x) for x, out in zip(parts, outs)]
        return [x + out.view_as(x) for x, out in zip(parts, outs)]

    def forward_batched(self, x: Tensor, *, rope: Tensor, layout: WindowLayout, h: Tensor | None = None,
                        defer: bool = False, fusions: Sequence[str] = ()):
        """:meth:`forward` of ``B`` same-length sequences ``x`` ``[B, N, C]`` with one rotary table and
        window (the decoder's guided + unguided pass): norms, adds, the attention's GEMMs
        (:meth:`GatedAttention.forward_batched`) and a dense feed-forward's GEMMs run once over all
        ``B * N`` rows; a MoE feed-forward routes and runs its shared expert per sequence and its routed
        experts in one call (:meth:`MoEFeedForward.forward_many`). Row ``b`` equals :meth:`forward` of
        ``x[b:b + 1]`` bitwise.

        ``h``: the block's ln_in output when the caller computed it (fused into the block entry).
        ``defer`` (dense feed-forward only): return ``(x, delta)`` without the final residual add, which
        the next block's entry fuses. ``fusions`` (B = 2, PRAXIS_DECODER_BATCHED_FUSIONS): "attn_add"
        runs the attention residual + ln_out as praxis.add_block_rms_norm over the two ``[1, N, C]``
        rows views; "moe_skip" adds the residual in the routed experts' finalize (skip). Both are the
        lockstep path's ops (:meth:`forward_many`), the same roundings."""
        b, s, c = x.shape
        fused = b == 2
        if h is None:
            h = ops.call("praxis.block_rms_norm", x, self.ln_in.weight, self.s, self.ln_in.eps)
        attn = self.mha.forward_batched(h, rope=rope, layout=layout)
        if fused and "attn_add" in fusions:
            mid, hmid = ops.call("praxis.add_block_rms_norm", [x[i:i + 1] for i in range(b)],
                                 [attn[i:i + 1] for i in range(b)], self.ln_out.weight, self.s, self.ln_out.eps)
            x, h = mid.view(b, s, c), hmid.view(b, s, c)
        else:
            x = x + attn
            h = ops.call("praxis.block_rms_norm", x, self.ln_out.weight, self.s, self.ln_out.eps)
        del attn
        if not isinstance(self.ffn, MoEFeedForward):
            out = self.ffn(h)
            return (x, out) if defer else x + out
        if defer:
            raise ValueError("defer is for dense feed-forward blocks")
        # the residual add x + ffn(h) runs in the routed experts' finalize (skip), as in forward_many
        # (main's path for every B; "moe_skip" is this same fusion): one fresh [B * N, C] buffer
        # (x is a fresh contiguous [B, N, C], read only)
        # a live window (idea 170): each set's router takes the whole window's split, as in forward_many
        route_sizes = [layout.full_tokens] * b if layout.first_chunk else None
        out = self.ffn.forward_many(h.view(b * s, c), [s] * b, skip=x.reshape(b * s, c), flat=True,
                                    route_sizes=route_sizes)
        return out.view(b, s, c)


def batched_fusions(rows: int) -> tuple[str, ...]:
    """PRAXIS_DECODER_BATCHED_FUSIONS for a decoder pair of ``rows`` rows per pass (host-side table lookup):
    a tuple of fusion names, or a table ``((max_rows | None, names), ...)``, the first entry with
    ``rows <= max_rows`` (None: any) wins."""
    table = praxis_settings.PRAXIS_DECODER_BATCHED_FUSIONS
    if not table:
        return ()
    if all(isinstance(t, str) for t in table):
        return tuple(table)
    for max_rows, names in table:
        if max_rows is None or rows <= int(max_rows):
            return tuple(names)
    return ()


def _rows_batch(outs: Sequence[Tensor], b: int, s: int, c: int) -> Tensor:
    """``[b, s, c]`` over ``outs``, the ``b`` consecutive ``[s, c]`` row splits of one contiguous buffer
    (a view; host-side pointer checks only), else their stack (a copy, the same values)."""
    o0 = outs[0]
    step = s * c * o0.element_size()
    if (len(outs) == b and all(o.shape == (s, c) and o.is_contiguous() for o in outs)
            and all(o.data_ptr() == o0.data_ptr() + i * step for i, o in enumerate(outs))):
        return o0.as_strided((b, s, c), (s * c, c, 1))
    return torch.stack(list(outs))


class Transformer(nn.Module):
    """A stack of blocks with a shared rotary table.

    The first ``num_dense`` blocks have a dense feed-forward, the rest a mixture of experts. With
    ``mod_dim`` set, each block first modulates its input with a linear map of the per-token
    conditioning.
    """

    def __init__(
        self,
        *,
        depth: int,
        num_dense: int,
        dim: int,
        head_dim: int,
        num_kv_heads: int,
        dense_hidden: int,
        expert_hidden: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
        mod_dim: int | None,
        rope_effective_dim: int,
        rope_base: int,
        rope_table_size: int,
        flex_backend: FlexBackend,
    ) -> None:
        super().__init__()
        self.rope = RotaryTable(
            dim=head_dim,
            effective_dim=rope_effective_dim,
            base=rope_base,
            table_size=rope_table_size,
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(
                ffn=(
                    SwiGLUFeedForward(dim, dense_hidden)
                    if i < num_dense
                    else MoEFeedForward(
                        dim=dim,
                        hidden=expert_hidden,
                        num_experts=num_experts,
                        top_k=top_k,
                        routed_scaling_factor=routed_scaling_factor,
                    )
                ),
                dim=dim,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                layer_index=i + 1,
                flex_backend=flex_backend,
            )
            for i in range(depth)
        )
        self.modulators: nn.ModuleList | None = None
        if mod_dim is not None:
            self.modulators = nn.ModuleList(nn.Linear(mod_dim, 2 * dim) for _ in range(depth))
        # (weight [depth * 2C, mod_dim], bias [depth * 2C]): the modulators concatenated, derived
        # after the weights are attached (pack_modulators); a plain attribute, not a state-dict entry
        self.modulators_packed: tuple[Tensor, Tensor] | None = None

    def pack_modulators(self) -> None:
        """Derive the concatenated modulator weights for praxis.decoder_mod_rows "packed"."""
        if self.modulators is None or any(m.weight.is_meta for m in self.modulators):
            return
        with torch.no_grad():
            self.modulators_packed = (
                torch.cat([m.weight for m in self.modulators], dim=0).contiguous(),
                torch.cat([m.bias for m in self.modulators], dim=0).contiguous(),
            )

    def _mod_rows(self, cond: Tensor) -> list[Tensor]:
        mods = self.modulators
        return ops.call("praxis.decoder_mod_rows", cond, [m.weight for m in mods], [m.bias for m in mods],
                        self.modulators_packed)

    def forward(
        self,
        x: Tensor,
        *,
        rope_ids: Tensor,
        layout: WindowLayout,
        cond: Tensor | None = None,
        cond_registers: int = 0,
        cond_patch: tuple[int, int] = (1, 1),
        tap_blocks: Sequence[int] = (),
    ) -> tuple[Tensor, list[Tensor]]:
        """Run all blocks on ``x``; return the output and the outputs of ``tap_blocks``.

        Args:
            x: ``[B, N, C]`` tokens in the order of ``layout``.
            rope_ids: ``[B, N]`` int64 rotary positions.
            layout: Layout of the ``N`` tokens.
            cond: ``[B, F, h, w, mod_dim]`` conditioning of the modulators; per token it is cond
                upsampled by ``cond_patch`` to the token grid, zero on the ``cond_registers`` first
                tokens (op praxis.decoder_block_modulation).
            tap_blocks: Blocks whose outputs to return, in this order.
        """
        rope = self.rope.cached(rope_ids)[:, : x.size(-2)]
        taps: dict[int, Tensor] = {}
        rows = self._mod_rows(cond) if self.modulators is not None else None
        for i, block in enumerate(self.blocks):
            if self.modulators is not None:
                mod = self.modulators[i]
                x = ops.call("praxis.decoder_block_modulation", x, cond, mod.weight, mod.bias,
                             cond_registers, cond_patch, rows=rows[i])
            x = block(x, rope=rope, layout=layout)
            if i in tap_blocks:
                taps[i] = x
        return x, [taps[i] for i in tap_blocks]

    def forward_many(
        self,
        xs: Sequence[Tensor],
        *,
        rope_ids: Sequence[Tensor],
        layouts: Sequence[WindowLayout],
        conds: Sequence[Tensor] | None = None,
        cond_registers: int = 0,
        cond_patch: tuple[int, int] = (1, 1),
        tap_blocks: Sequence[int] = (),
        row_caches: Sequence[RowCache] | None = None,
        live_last: Sequence[tuple[int, int] | None] | None = None,
    ) -> list[tuple[Tensor, list[Tensor]]]:
        """:meth:`forward` of several ``[1, N_i, C]`` sequences in lockstep, block by block (see
        :meth:`TransformerBlock.forward_many`); returns each sequence's ``(output, taps)``.
        ``conds`` holds each sequence's modulator conditioning.

        ``rope_ids`` entries that are the same tensor share one rotary table.

        ``row_caches`` (unmodulated stacks; one :class:`RowCache` per sequence, all empty or all
        filled): empty, the stack runs as without them and each cache keeps what its rows outside the
        span need (every block's k / v there, the taps there, the rotary table) and becomes filled;
        filled, ``xs`` are each sequence's span rows only (whose rows outside the span are those the
        cache kept: they read no span row), and the outputs are the span rows, the taps whole-window
        (kept rows with the span rows written in; None for a cache that keeps no taps).

        With PRAXIS_DECODER_ROW_BATCH (read per call), a modulated stack whose sequences are one input
        tensor, one positions tensor and one layout (the decoder's guided + unguided pass) runs them
        as one ``[B, N, C]`` batch (:meth:`_forward_batched`), bitwise the same outputs, when N is at
        most PRAXIS_DECODER_ROW_BATCH_MAX_ROWS (0: any N; a host-side shape, no sync).

        ``live_last`` (idea 212; an unmodulated stack, whole windows, no filled cache): per sequence None or
        ``(start, rows)``, the only rows of the last block's output anything reads (and its tap is not read):
        the last block runs those rows (TransformerBlock.forward_many ``live``); that sequence's output is
        ``[1, rows, C]`` and its last block's tap None.
        """
        max_rows = int(praxis_settings.PRAXIS_DECODER_ROW_BATCH_MAX_ROWS)
        if (self.modulators is not None and conds is not None and len(xs) > 1
                and bool(praxis_settings.PRAXIS_DECODER_ROW_BATCH)
                and (max_rows <= 0 or xs[0].size(-2) <= max_rows)
                and all(x is xs[0] for x in xs) and all(r is rope_ids[0] for r in rope_ids)
                and all(lay == layouts[0] for lay in layouts) and len(conds) == len(xs)):
            return self._forward_batched(xs[0], rope_ids=rope_ids[0], layout=layouts[0], conds=conds,
                                         cond_registers=cond_registers, cond_patch=cond_patch,
                                         tap_blocks=tap_blocks)
        if row_caches is not None:
            if self.modulators is not None or len(row_caches) != len(xs) or len({c.filled for c in row_caches}) != 1:
                raise ValueError("row caches: an unmodulated stack, one per sequence, all empty or all filled")
        filled = row_caches is not None and row_caches[0].filled
        ropes: list[Tensor] = []
        if filled:
            ropes = [c.rope.narrow(1, c.start, c.rows) for c in row_caches]
        else:
            for j, (x, ids) in enumerate(zip(xs, rope_ids)):
                same = next((k for k in range(j) if rope_ids[k] is ids), None)
                ropes.append(ropes[same] if same is not None else self.rope.cached(ids)[:, : x.size(-2)])
            for c, rope in zip(row_caches or (), ropes):
                c.rope = rope
        tap = (lambda j, i, x: x) if row_caches is None else (lambda j, i, x: row_caches[j].tap(i, x))   # noqa: E731
        xs = list(xs)
        taps: list[dict[int, Tensor]] = [{} for _ in xs]
        rows = None
        if self.modulators is not None:
            if conds is None:
                raise ValueError("this stack modulates its input: pass conds")
            rows = [self._mod_rows(cond) for cond in conds]
        # A dense block's final residual add is deferred into the next block's entry (an untapped
        # block with a successor): x_{i+1} = x + delta is formed there, fused with the modulation
        # and / or ln_in (praxis.add_block_rms_norm, praxis.decoder_block_entry).
        deltas: list[Tensor] | None = None
        pending_tap: int | None = None   # a deferred block's tap, recorded once its output exists
        last = len(self.blocks) - 1
        # PRAXIS_PAIR_STREAMS (read per call): the encoder pair's per-pass halves on two streams
        # (TransformerBlock.forward_many pair_streams); the modulated decoder keeps main's composition
        pair_streams = int(praxis_settings.PRAXIS_PAIR_STREAMS) if self.modulators is None else 0
        for i, block in enumerate(self.blocks):
            hs = None
            sizes = [int(x.size(1)) for x in xs]
            if self.modulators is not None:   # (a modulated stack never defers a tapped block: its x is not formed)
                mod = self.modulators[i]
                x_mod, h = ops.call("praxis.decoder_block_entry", xs, list(conds), mod.weight, mod.bias,
                                    cond_registers, cond_patch, block.ln_in.weight, block.s, block.ln_in.eps,
                                    rows=[r[i] for r in rows], ds=deltas)
                xs, hs = list(x_mod.split(sizes, dim=1)), list(h.split(sizes, dim=1))
            elif deltas is not None:
                x_new, h = ops.call("praxis.add_block_rms_norm", xs, deltas, block.ln_in.weight, block.s,
                                    block.ln_in.eps)
                xs, hs = list(x_new.split(sizes, dim=1)), list(h.split(sizes, dim=1))
                if pending_tap is not None:
                    for j, x in enumerate(xs):
                        taps[j][pending_tap] = tap(j, pending_tap, x)
            deltas, pending_tap = None, None
            if i < last and not isinstance(block.ffn, MoEFeedForward) and (
                    self.modulators is None or i not in tap_blocks):
                xs, deltas = block.forward_many(xs, ropes=ropes, layouts=layouts, hs=hs, defer=True,
                                                pair_streams=pair_streams, caches=row_caches, index=i)
                pending_tap = i if i in tap_blocks else None
            else:
                live = live_last if i == last else None
                xs = block.forward_many(xs, ropes=ropes, layouts=layouts, hs=hs, pair_streams=pair_streams,
                                        caches=row_caches, index=i, live=live)
                if i in tap_blocks:
                    for j, x in enumerate(xs):
                        taps[j][i] = None if live is not None and live[j] is not None else tap(j, i, x)
        for c in row_caches or ():
            c.filled = True
        return [(x, [t[i] for i in tap_blocks]) for x, t in zip(xs, taps)]

    def _forward_batched(self, x: Tensor, *, rope_ids: Tensor, layout: WindowLayout, conds: Sequence[Tensor],
                         cond_registers: int, cond_patch: tuple[int, int],
                         tap_blocks: Sequence[int]) -> list[tuple[Tensor, list[Tensor]]]:
        """:meth:`forward_many` of ``B = len(conds)`` copies of one input ``x`` ``[1, N, C]`` under their
        own conditionings, as one ``[B, N, C]`` batch: every block's modulator rows from one GEMM over
        all conditionings (praxis.decoder_mod_rows at B), block 0's modulation broadcasting ``x`` (batch
        stride 0) into one ``[B, N, C]`` buffer, then :meth:`TransformerBlock.forward_batched`. Each
        sequence's output (a ``[1, N, C]`` view) equals its :meth:`forward` bitwise."""
        b = len(conds)
        rope = self.rope.cached(rope_ids)[:, : x.size(-2)]
        cond = torch.cat(list(conds))   # [B, F, h, w, C]
        rows = self._mod_rows(cond)     # per block [B, 1 + F * h * w, 2C]
        xb = x.expand(b, -1, -1)
        s, c = int(x.size(-2)), int(x.size(-1))
        # PRAXIS_DECODER_BATCHED_FUSIONS (B = 2; read per call, host-side): which of the lockstep path's
        # residual-stream fusions this path runs (each bitwise the composition; the per-shape choice is
        # the measured faster one, settings/rtx_pro_6000.py). "entry0" / "entry": block 0's / the other
        # blocks' modulation + ln_in as praxis.decoder_block_entry over the two [1, N, C] sequences
        # (block 0: the one input read twice); "defer": a dense block's final add fused into the next
        # block's entry (needs "entry"); "attn_add" / "moe_skip": see TransformerBlock.forward_batched.
        fusions = batched_fusions(s) if b == 2 else ()
        taps: dict[int, Tensor] = {}
        deltas: Tensor | None = None   # a deferred dense block's [B, N, C] delta (its output is xb + delta)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            mod = self.modulators[i]
            h = None
            if ("entry0" if i == 0 else "entry") in fusions:
                xs = [x, x] if i == 0 else [xb[j:j + 1] for j in range(b)]
                x_mod, h = ops.call("praxis.decoder_block_entry", xs, list(conds), mod.weight, mod.bias,
                                    cond_registers, cond_patch, block.ln_in.weight, block.s, block.ln_in.eps,
                                    rows=[rows[i][j:j + 1] for j in range(b)],
                                    ds=None if deltas is None else [deltas[j:j + 1] for j in range(b)])
                xb, h = x_mod.view(b, s, c), h.view(b, s, c)
            else:
                if deltas is not None:
                    xb = xb + deltas
                xb = ops.call("praxis.decoder_block_modulation", xb, cond, mod.weight, mod.bias,
                              cond_registers, cond_patch, rows=rows[i])
            deltas = None
            if ("defer" in fusions and "entry" in fusions and i < last and i not in tap_blocks
                    and not isinstance(block.ffn, MoEFeedForward)):
                xb, deltas = block.forward_batched(xb, rope=rope, layout=layout, h=h, defer=True, fusions=fusions)
            else:
                xb = block.forward_batched(xb, rope=rope, layout=layout, h=h, fusions=fusions)
            if i in tap_blocks:
                taps[i] = xb
        return [(xb[j:j + 1], [taps[i][j:j + 1] for i in tap_blocks]) for j in range(b)]


class RowCache:
    """What one guidance pass of the encoder over one window of one call keeps for its later denoise
    steps (idea 36; coach notes 1368(2), 1495(C)): an exact memo of rows whose inputs are bitwise the
    same at every step.

    The span ``[start, start + rows)`` is the window's noised rows. The rows outside it (registers,
    anchor, text; the clean frames) carry no timestep (the clean frames are modulated at t = 0) and the
    window mask lets them read no noised row, so every block computes them, and their k / v, the same
    at every step of the call's pass. The first step runs the whole window and keeps, per block, k and
    v outside the span (k and v head-major ``[1, Hkv, *, D]``), the taps outside it (when the pass's
    taps are read) and the rotary table; a later step runs the span's rows only and attends over the
    kept k / v with the span's fresh ones in between. One cache per (call, pass): made by
    PraxisTransformer.forward_pair from the call's memo, dropped with it when the call's sampling ends;
    never shared by passes or calls. Each pass's tensors are made and read on that pass's stream
    (PRAXIS_PAIR_STREAMS: pass 1 on the side stream).
    """

    def __init__(self, *, keep_taps: bool = True, keep: bool = True) -> None:
        self.filled = False
        self.keep = keep            # False: a placeholder pass that keeps nothing (never read again)
        self.keep_taps = keep_taps and keep
        self.start = 0
        self.rows = 0
        self.num_tokens = 0
        self.rope: Tensor | None = None
        self.kv: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        self.taps: dict[int, tuple[Tensor, Tensor]] = {}
        self.meta: dict = {}
        self._scratch: Tensor | None = None

    def set_span(self, start: int, rows: int, num_tokens: int) -> None:
        self.start, self.rows, self.num_tokens = int(start), int(rows), int(num_tokens)

    def keep_kv(self, block: int, k: Tensor, v: Tensor) -> Tensor:
        """First step: keep block's k / v ``[1, H, N, D]`` outside the span; returns v head-major
        contiguous (the same values; the attention reads it in place of the head view). A placeholder
        (``keep=False``) keeps nothing and returns v as given."""
        if not self.keep:
            return v
        v = v.contiguous()
        s, e = self.start, self.start + self.rows
        self.kv[block] = (k[:, :, :s].clone(), k[:, :, e:].clone(), v[:, :, :s].clone(), v[:, :, e:].clone())
        return v

    def window_kv(self, block: int, k_rows: Tensor, v_rows: Tensor) -> tuple[Tensor, Tensor]:
        """Later step: the whole window's k and v, head-major, the span's fresh rows between the kept."""
        kh, kt, vh, vt = self.kv[block]
        return torch.cat([kh, k_rows, kt], dim=2), torch.cat([vh, v_rows, vt], dim=2)

    def whole(self, x_rows: Tensor) -> Tensor:
        """A ``[1, N, C]`` buffer (zeros outside the span, made once per cache) with the span's rows
        ``x_rows`` written in: GEMMs whose cuBLAS kernel depends on the row count run on it (GEMM rows
        are independent; the kernel is picked by shape, so the span's rows get the whole window's bits)."""
        if self._scratch is None or self._scratch.shape[-1] != x_rows.shape[-1]:
            self._scratch = x_rows.new_zeros(1, self.num_tokens, x_rows.shape[-1])
        self._scratch.narrow(1, self.start, self.rows).copy_(x_rows)
        return self._scratch

    def tap(self, block: int, x: Tensor) -> Tensor | None:
        """The whole-window tap of ``block``: on the first step ``x`` itself (its rows outside the span
        kept when the taps are read); on a later step the kept rows with the span's ``x`` between them,
        or None when this pass's taps are not read."""
        if not self.filled:
            if self.keep_taps:
                self.taps[block] = (x[:, :self.start].clone(), x[:, self.start + self.rows:].clone())
            return x
        if not self.keep_taps:
            return None
        head, tail = self.taps[block]
        return torch.cat([head, x, tail], dim=1)


# The served implementations every op of the encoder's span-rows step was proven at: row for row the
# same bits as the whole-window call (experiments/czeo/rows_count_check.py); with any other selection
# (the reference ops, a trace) the encoder runs the whole window every step.
ROWS_SERVED_OPS = {
    "praxis.window_attention": "fa2", "praxis.window_attention_many": "streams",
    "praxis.window_attention_rows": "fa2", "praxis.window_attention_rows_many": "streams",
    "praxis.moe_route": "fused", "praxis.moe_experts": "cuda", "praxis.shared_expert": "fused",
    "praxis.dense_swiglu": "gemm_fused", "praxis.qk_rope_norm": "triton", "praxis.attn_gate_merge": "triton",
    "praxis.block_rms_norm": "cuda", "praxis.add_block_rms_norm": "cuda", "praxis.modulate_rows": "triton",
    # idea 182: the gated stream-K store (bitwise the two ops above; main's two ops when the setting is off)
    "praxis.window_attention_gated": "sk", "praxis.window_attention_rows_gated": "sk",
    "praxis.window_attention_many_gated": "streams", "praxis.window_attention_rows_many_gated": "streams",
}


# Idea 212 (PRAXIS_ENCODER_LAST_BLOCK_LIVE): the encoder's last block over the noised rows of a pass whose taps
# nobody reads runs the row-cached step's ops at its layout and start (window_attention_rows, out_proj at the
# span's rows, the router at the whole window's split, the shared / routed experts on the rows), so it is proven
# at the same served implementations, plus the dense GEMMs' (out_proj at the span's row count).
LAST_BLOCK_LIVE_SERVED_OPS = {**ROWS_SERVED_OPS, "praxis.dense_linear": "lt_pinned"}


def _impls(entry: str | tuple[str, ...]) -> tuple[str, ...]:
    return (entry,) if isinstance(entry, str) else tuple(entry)


def served_mismatches(table: dict[str, str | tuple[str, ...]] | None = None) -> list[tuple[str, tuple[str, ...], str]]:
    """``(op, proven impls, selected impl)`` of every entry of ``table`` (default ROWS_SERVED_OPS) whose selected
    implementation is not one it was proven at (host-only)."""
    out = []
    for name, entry in (ROWS_SERVED_OPS if table is None else table).items():
        sel = ops.selected(name)
        if sel not in _impls(entry):
            out.append((name, _impls(entry), sel))
    return out


def rows_ops_served(table: dict[str, str | tuple[str, ...]] | None = None) -> bool:
    """Whether every op of the span-rows step (or of ``table``) has one of its proven implementations selected
    (host-only). An entry is one impl name or a tuple of impls proven bitwise to one another."""
    return all(ops.selected(name) in _impls(entry)
               for name, entry in (ROWS_SERVED_OPS if table is None else table).items())


# The served implementations every op of the decoder's live window (idea 170, stage A) was proven at: each live
# row the whole window's bits (experiments/czeo/stagea_live_rows.py); with any other selection (the reference
# ops, a trace) the decoder runs the whole window.
DEAD_CONTEXT_SERVED_OPS = {
    "praxis.window_attention": "fa2", "praxis.window_attention_many": "streams",
    "praxis.moe_route": "fused", "praxis.moe_experts": "cuda", "praxis.shared_expert": "fused",
    "praxis.dense_swiglu": "gemm_fused", "praxis.dense_linear": "lt_pinned", "praxis.dense_matmul": "lt_pinned",
    "praxis.qk_rope_norm": "triton", "praxis.attn_gate_merge": "triton",
    # the Triton and CUDA (landing 86, kernels/row_norm) norms and block entry: proven bitwise to one another
    "praxis.block_rms_norm": ("triton", "cuda"), "praxis.add_block_rms_norm": ("triton", "cuda"),
    "praxis.modulate_rows": "triton",
    "praxis.decoder_mod_rows": "packed", "praxis.decoder_block_modulation": "triton",
    "praxis.decoder_block_entry": ("triton", "cuda"),
}
