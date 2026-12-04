# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill all-reduce -> lagged mHC boundary, pipelined in row chunks.

An eager prefill boundary of this ModelCore is ``AR(x)`` on ``[T, hidden]`` (the attention's o_b
partial, or the previous layer's MoE partial) followed by the row-wise lagged boundary
``mHC.fused_hc_lagged``. Its residual stream is replicated over attention TP, so on SM120 that
boundary is the deterministic composition ``mhc_post_mapping`` + ``mhc_pre_mapping_fused``
(``mhc_cuda.mhc_fused_hc(deterministic=True)``). Here the rows are split into ``k`` chunks: chunk
``c``'s all-reduce runs on one comm stream, strictly in chunk order, and the boundary of chunk ``c``
runs while ``AR(c + 1)`` is in flight. Each chunk writes its rows of preallocated full-size outputs:
the post update straight into the new residual stream, the pre-mapping with the tactic the
autotuner picks for the full ``T`` (pinned for every chunk). Both are row-local, so every output is
bitwise the unpipelined boundary's.

Chunking: ``k(T) = max(2, round(T / PIPELINE_CHUNK_ROWS))``, starts aligned to ``ROW_ALIGN``, no chunk
below ``MIN_CHUNK_ROWS``. 1024-row chunks leave SMs for the all-reduce next to the boundary kernels;
2048-row chunks fill every SM, and the two then serialize.
``PIPELINE_MIN_ROWS``: smallest pipelined boundary (each pipelined boundary adds host launch work,
which a host-paced 2048-row prefill would pay one for one). ``PIPELINE_MAX_ROWS``: largest
(the served ``max_num_tokens``).

Stream roles: up to ``SWAP_ABOVE_ROWS`` rows the chunk all-reduces run on a high-priority comm stream
and the chunk boundaries on the caller's stream. Above it the roles swap: the all-reduces run on the
caller's stream and the boundaries on a side stream, so every allocation of the boundary (the chunk
all-reduce outputs included) lands in the caller stream's allocator pool, as without pipelining; the
comm-stream roles kept ~T x hidden x 2 bytes of chunk outputs in the comm stream's pool, which pushed
the 8192-row warm-up peak out of memory. Same kernels, bounds and tactic in both roles.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

# A chunk below 2 MiB (205 rows x 5120 BF16) would leave the size-gated all-reduce strategies.
MIN_CHUNK_ROWS = 256
# Chunk starts on multiples of the mHC tuning bucket step.
ROW_ALIGN = 128

PIPELINE_CHUNK_ROWS = 1024
PIPELINE_MIN_ROWS = 4096
PIPELINE_MAX_ROWS = 8192
SWAP_ABOVE_ROWS = 6144


def k_for(rows: int) -> int:
    return max(2, int(round(rows / PIPELINE_CHUNK_ROWS)))


def chunk_bounds(rows: int, k: int, min_chunk_rows: int = MIN_CHUNK_ROWS, align: int = ROW_ALIGN):
    """Row bounds ``[(a, b), ...]`` of ``k`` near-equal chunks (starts aligned), or None when fewer
    than two chunks fit."""
    if k <= 1 or rows < 2 * min_chunk_rows:
        return None
    k = min(k, rows // min_chunk_rows)
    if k <= 1:
        return None
    step = -(-rows // k)
    step = -(-step // align) * align
    bounds = []
    a = 0
    while a < rows:
        b = min(rows, a + step)
        bounds.append((a, b))
        a = b
    if len(bounds) >= 2 and bounds[-1][1] - bounds[-1][0] < min_chunk_rows:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    return bounds if len(bounds) >= 2 else None


def plan(rows: int):
    """The shape part of the decision: chunk bounds for a ``rows``-row boundary, or None."""
    if rows < max(PIPELINE_MIN_ROWS, 2 * MIN_CHUNK_ROWS) or rows > PIPELINE_MAX_ROWS:
        return None
    return chunk_bounds(rows, k_for(rows))


def boundary_applies(mhc) -> bool:
    """Whether ``mhc.fused_hc_lagged`` at prefill sizes is the deterministic composition that the
    pipeline reproduces chunk by chunk: a TP-replicated stream on SM120 (no ``mega_mhc``, no
    single-pass boundary at these sizes) without a forced fixed tactic."""
    return (
        bool(getattr(mhc, "replicated", False))
        and mhc.mult == 4
        and torch.cuda.get_device_capability() == (12, 0)
        and os.getenv("FORCE_DETERMINISTIC", "0") != "1"
        and os.getenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0") != "1"
    )


class _Boundary:
    """One lagged boundary's inputs, outputs and pinned pre-mapping tactic, filled chunk by chunk."""

    def __init__(self, mhc, x_partial, residual_prev, post_prev, comb_prev, pre_mix, norm_weight,
                 norm_eps):
        from tensorrt_llm._torch.autotuner import AutoTuner
        from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
            MhcPreMappingRunner,
            _get_pre_mapping_runner,
        )

        n = mhc.mult
        hidden = mhc.hidden_size
        self.mhc = mhc
        self.outer_shape = residual_prev.shape[:-2]
        self.res_prev = residual_prev.reshape(-1, n, hidden).contiguous()
        rows = self.res_prev.shape[0]
        self.rows = rows
        self.x = x_partial.reshape(rows, hidden).contiguous()
        self.post_prev = post_prev.reshape(rows, n).to(torch.float32).contiguous()
        self.comb_prev = comb_prev.reshape(rows, n, n).to(torch.float32).contiguous()
        self.pre_ext = pre_mix.reshape(rows, n).to(torch.float32).contiguous()
        self.fn = mhc.fn.contiguous()
        self.scale = mhc.scale.to(torch.float32).contiguous()
        self.base = mhc.base.to(torch.float32).contiguous()
        self.norm_weight = norm_weight
        self.norm_eps = norm_eps
        self.runner = _get_pre_mapping_runner(
            n=n,
            hidden_size=hidden,
            rms_eps=mhc.norm_eps,
            hc_pre_eps=mhc.eps,
            hc_sinkhorn_eps=mhc.sinkhorn_eps,
            hc_post_mult_value=mhc.post_mult_value,
            sinkhorn_repeat=mhc.sinkhorn_iters,
        )
        # The tactic mhc_pre_mapping_fused picks for the full boundary, looked up on every call (a
        # forward before warm-up tuning gets the fallback, which a cache would keep).
        _, self.tactic = AutoTuner.get().choose_one(
            "trtllm::mhc_pre_mapping",
            [self.runner],
            MhcPreMappingRunner.tuning_config,
            [self.res_prev.view(rows, n * hidden), self.fn, self.res_prev, self.scale, self.base],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            pre_mix_ext=self.pre_ext,
        )
        dev = self.x.device
        self.residual = torch.empty_like(self.res_prev)
        self.post = torch.empty((rows, n), dtype=torch.float32, device=dev)
        self.comb = torch.empty((rows, n * n), dtype=torch.float32, device=dev)
        self.layer_input = torch.empty((rows, hidden), dtype=self.x.dtype, device=dev)
        self.pre = torch.empty((rows, n), dtype=torch.float32, device=dev)

    def chunk(self, a: int, b: int, y: torch.Tensor) -> None:
        """Rows ``[a, b)`` of the boundary from their all-reduced ``y``."""
        n, hidden = self.mhc.mult, self.mhc.hidden_size
        m = b - a
        residual = self.residual[a:b]
        torch.ops.trtllm.mhc_post_mapping(
            self.res_prev[a:b], y.contiguous(), self.post_prev[a:b], self.comb_prev[a:b], residual,
            m, hidden
        )
        post, comb, layer_input, pre = self.runner(
            inputs=[residual.view(m, n * hidden), self.fn, residual, self.scale, self.base],
            tactic=self.tactic,
            norm_weight=self.norm_weight,
            norm_eps=self.norm_eps,
            pre_mix_ext=self.pre_ext[a:b],
        )
        self.post[a:b].copy_(post)
        self.comb[a:b].copy_(comb)
        self.layer_input[a:b].copy_(layer_input)
        self.pre[a:b].copy_(pre)

    def outputs(self):
        """``fused_hc_lagged``'s ``(residual, pre, post, comb, layer_input)``."""
        n, hidden = self.mhc.mult, self.mhc.hidden_size
        shape = self.outer_shape
        return (
            self.residual.view(*shape, n, hidden),
            self.pre.view(*shape, n, 1),
            self.post.view(*shape, n, 1),
            self.comb.view(*shape, n, n),
            self.layer_input.view(*shape, hidden),
        )


class ArBoundaryPipeline:
    """One per model: owns the streams and events of every pipelined boundary."""

    def __init__(self, priority: int = -1):
        self._priority = priority
        self._stream: Optional[torch.cuda.Stream] = None
        self._side_stream: Optional[torch.cuda.Stream] = None
        self._events: list[torch.cuda.Event] = []

    @property
    def stream(self) -> torch.cuda.Stream:
        if self._stream is None:
            self._stream = torch.cuda.Stream(priority=self._priority)
        return self._stream

    @property
    def side_stream(self) -> torch.cuda.Stream:
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(priority=0)
        return self._side_stream

    def _event(self, i: int) -> torch.cuda.Event:
        # Reused across calls: each is recorded and waited on within one call, in order.
        while len(self._events) <= i:
            self._events.append(torch.cuda.Event())
        return self._events[i]

    def run(
        self,
        allreduce_fn: Callable[[torch.Tensor], torch.Tensor],
        mhc,
        x_partial: torch.Tensor,
        residual_prev: torch.Tensor,
        post_mix_prev: torch.Tensor,
        comb_mix_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        norm_eps: float,
        bounds,
    ):
        """``mhc.fused_hc_lagged(allreduce_fn(x_partial), residual_prev, ...)`` with the chunk
        all-reduces overlapped with the chunk boundaries.

        ``allreduce_fn(rows)`` returns the all-reduced rows; it is called once per chunk, in chunk
        order. Returns ``fused_hc_lagged``'s 5-tuple ``(residual, pre, post, comb, layer_input)``.
        """
        if norm_weight is not None and norm_weight.dtype != torch.bfloat16:
            norm_weight = norm_weight.to(torch.bfloat16)
        if norm_weight is not None:
            norm_weight = norm_weight.contiguous()
        boundary = _Boundary(mhc, x_partial, residual_prev, post_mix_prev, comb_mix_prev, pre_mix,
                             norm_weight, norm_eps)
        if boundary.rows > SWAP_ABOVE_ROWS:
            self._run_swap(allreduce_fn, boundary, bounds)
        else:
            self._run_comm(allreduce_fn, boundary, bounds)
        return boundary.outputs()

    def _run_comm(self, allreduce_fn, boundary: _Boundary, bounds) -> None:
        """Chunk all-reduces on the comm stream, chunk boundaries on the caller's stream."""
        main = torch.cuda.current_stream()
        comm = self.stream
        comm.wait_stream(main)
        x = boundary.x
        ys = []
        with torch.cuda.stream(comm):
            for i, (a, b) in enumerate(bounds):
                ys.append(allreduce_fn(x[a:b]))
                self._event(i).record(comm)
        x.record_stream(comm)
        for i, ((a, b), y) in enumerate(zip(bounds, ys)):
            main.wait_event(self._event(i))
            y.record_stream(main)
            boundary.chunk(a, b, y)

    def _run_swap(self, allreduce_fn, boundary: _Boundary, bounds) -> None:
        """Chunk all-reduces on the caller's stream, chunk boundaries on the side stream.

        Every tensor of the boundary is allocated on the caller's stream (the outputs in
        ``_Boundary``, the chunk all-reduce outputs by the all-reduce on that stream); each stays
        referenced until the caller's stream has waited for the side stream's last chunk, so the
        allocator cannot hand its blocks out while a side kernel still uses them. The side-stream
        chunk temporaries are released only after that wait as well.
        """
        main = torch.cuda.current_stream()
        side = self.side_stream
        x = boundary.x
        ys = []
        for i, (a, b) in enumerate(bounds):
            y = allreduce_fn(x[a:b])
            ys.append(y)
            event = self._event(i)
            event.record(main)
            side.wait_event(event)
            with torch.cuda.stream(side):
                boundary.chunk(a, b, y)
        done = self._event(len(bounds))
        done.record(side)
        main.wait_event(done)
        del ys
