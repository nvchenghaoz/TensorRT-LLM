# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer CUDA graph of the decoder-replay MoE window at 128 rows.

On an eager, context-only forward with decoder bounded replay engaged, the layers from the replay
split on run over the replayed tail. When that tail has exactly ``TAIL_ROWS`` (128) rows (one
prompt's final window), each such layer's MoE window -- the FFN mHC boundary (``hc_ffn`` lagged
entry with the post-attention RMSNorm), ``forward_MoE`` (router, routed and shared experts, TP
all-reduce) and, when the post update is not deferred, ``hc_ffn.post_mapping`` -- is captured once
into a CUDA graph and replayed on later steps. At 128 rows the eager window is host-launch bound.

The math is the eager math: the same Python runs inside the capture with ``do_multi_stream()``
still False, so the graph records the same kernels with the same tactics (the autotuner and
FlashInfer lookups resolve on the host at capture) and the same all-reduce (NCCL: the IPC combine
serves decode graphs only).

Engagement (the same on every TP rank, which all see the same batch): not a CUDA-graph forward,
not capturing, no breakable graph, no multi-stream, ``csa2_replay_query_rows`` set,
``num_generations == 0``, 128 rows, no spec metadata, no image rows, a non-hashed gate, no
attention DP, and neither TensorRT-LLM's nor FlashInfer's autotuner tuning. The caller adds the
window's own conditions (an unsplit eager FFN boundary, no MoE partial handed on). Each layer runs
its first ``WARM_CALLS`` eligible windows eagerly (warming the lookups at 128 rows), captures on
the next one, then replays.

Graphs share one private memory pool and replay in capture order within a step; each graph's
static outputs stay referenced, so no later capture reuses them. Captures use
``capture_error_mode="thread_local"`` so executor helper threads are not affected, and any implicit
sync inside the window fails the capture (the feature then disables itself on that rank and runs
eagerly; a failed capture executes nothing, so the rank's eager window keeps the collectives in
step with the other ranks' replays).
"""

from __future__ import annotations

import time
from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger

TAIL_ROWS = 128
WARM_CALLS = 1

_pool = None
_capture_stream: Optional[torch.cuda.Stream] = None
_disabled = False  # set on any capture failure: every later window runs eagerly


def _tuner_busy() -> bool:
    from tensorrt_llm._torch.autotuner import AutoTuner

    if AutoTuner.get().is_tuning_mode:
        return True
    try:
        from flashinfer.autotuner import AutoTuner as FiAutoTuner

        if FiAutoTuner.get().is_tuning_mode:
            return True
    except Exception:  # flashinfer missing
        pass
    return False


def eligible(layer, x_attn, attn_metadata, spec_metadata, image_mask) -> bool:
    """Cheap host checks; True only for the 128-row eager replay tail."""
    if _disabled or x_attn.dim() != 2 or x_attn.shape[0] != TAIL_ROWS:
        return False
    if spec_metadata is not None or image_mask is not None:
        return False
    if getattr(attn_metadata, "csa2_replay_query_rows", None) is None:
        return False
    if getattr(attn_metadata, "is_cuda_graph", False) or attn_metadata.num_generations != 0:
        return False
    if layer.mapping.enable_attention_dp or getattr(layer.mlp.gate, "is_hashed", False):
        return False
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

    if do_multi_stream() or torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
        return False
    return not _tuner_busy()


def moe_window(layer, x_attn, residual, post_mix, comb_mix, attn_pre, attn_metadata, input_ids):
    """The decoder layer's eager MoE window, as ``DeepseekV41DecoderLayer.forward`` runs it."""
    norm = layer.post_attention_layernorm
    residual, ffn_pre, post_mix, comb_mix, layer_input = layer.hc_ffn.fused_hc_lagged(
        x_attn,
        residual,
        post_mix,
        comb_mix,
        attn_pre,
        norm_weight=norm.weight,
        norm_eps=norm.variance_epsilon,
    )
    x_ffn = layer.forward_MoE(
        hidden_states=layer_input,
        attn_metadata=attn_metadata,
        spec_metadata=None,
        input_ids=input_ids,
        hidden_states_normalized=True,
    )
    if layer._v41_defer_post_mapping:
        return (residual, post_mix, comb_mix, x_ffn, ffn_pre)
    residual = layer.hc_ffn.post_mapping(
        x=x_ffn,
        residual=residual,
        post_layer_mix=post_mix,
        comb_res_mix=comb_mix,
    )
    return (residual, ffn_pre)


def _signature(tensors, deferred) -> tuple:
    return (deferred,) + tuple(
        None if t is None else (tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
        for t in tensors
    )


def _static_copy(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    s = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
    s.copy_(t)
    return s


class _LayerGraph:
    __slots__ = ("warm", "graph", "static_in", "static_out", "key")

    def __init__(self):
        self.warm = 0
        self.graph = None
        self.static_in = None
        self.static_out = None
        self.key = None


def _capture(layer, state: _LayerGraph, inputs, attn_metadata, key) -> bool:
    global _pool, _capture_stream, _disabled
    if _pool is None:
        _pool = torch.cuda.graph_pool_handle()
    if _capture_stream is None:
        _capture_stream = torch.cuda.Stream()
    static_in = tuple(_static_copy(t) for t in inputs)
    graph = torch.cuda.CUDAGraph()
    cur = torch.cuda.current_stream()
    _capture_stream.wait_stream(cur)
    t0 = time.perf_counter()
    try:
        with torch.cuda.stream(_capture_stream):
            graph.capture_begin(pool=_pool, capture_error_mode="thread_local")
            try:
                outs = moe_window(layer, *static_in[:5], attn_metadata, static_in[5])
            finally:
                graph.capture_end()
    except Exception as error:
        _disabled = True
        cur.wait_stream(_capture_stream)
        logger.error(
            f"DeepSeek-V4.1 tail MoE graph: rank {layer.mapping.rank} layer {layer.layer_idx} "
            f"capture failed ({error!r}); tail MoE graphs disabled, running eagerly"
        )
        return False
    cur.wait_stream(_capture_stream)
    state.graph = graph
    state.static_in = static_in
    state.static_out = outs
    state.key = key
    logger.debug(
        f"DeepSeek-V4.1 tail MoE graph: rank {layer.mapping.rank} layer {layer.layer_idx} "
        f"captured the {TAIL_ROWS}-row MoE window (deferred={layer._v41_defer_post_mapping}) "
        f"in {(time.perf_counter() - t0) * 1e3:.1f} ms host"
    )
    return True


def run(
    layer, x_attn, residual, post_mix, comb_mix, attn_pre, attn_metadata, input_ids
) -> Optional[Any]:
    """The graphed window's outputs (what ``moe_window`` returns), or None to run it eagerly.

    Call only when ``eligible`` holds. None means the caller runs its inline eager window (warm-up
    calls, signature changes, or a disabled feature).
    """
    state = getattr(layer, "_tail_moe_graph_state", None)
    if state is None:
        state = _LayerGraph()
        layer._tail_moe_graph_state = state
    inputs = (x_attn, residual, post_mix, comb_mix, attn_pre, input_ids)
    key = _signature(inputs, layer._v41_defer_post_mapping)
    if state.graph is None:
        if state.warm < WARM_CALLS:
            state.warm += 1
            return None
        if not _capture(layer, state, inputs, attn_metadata, key):
            return None
    elif key != state.key:
        return None
    else:
        for s, t in zip(state.static_in, inputs):
            if s is not None:
                s.copy_(t)
    state.graph.replay()
    return state.static_out
