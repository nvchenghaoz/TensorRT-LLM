# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the Praxis-1 pipeline serves on a GPU: the op implementations, the tuning profile, the DiT
velocity and the warmup that proves and pins the served paths.

Every compute step of the target is a named op (:mod:`.runtime.ops`) with a PyTorch reference.
:func:`configure` selects, per GPU, the implementation each op serves and applies the GPU's tuning
profile (:mod:`.runtime.settings`, ``tuning/``):

- SM120 / SM121 (RTX PRO 6000 Blackwell, DGX Spark): the kernels of the cz-inference-engine
  optimization run (czeo-praxis, 2026-12-15) and the ``rtx_pro_6000`` profile. Every switch of the
  profile is bitwise its off path; the ops are judged against their references by the op tests.
- SM100 / SM103: the routed experts on TRT-LLM's trtllm-gen BF16 MoE runner, the window attention on
  compiled FlexAttention, every other op on its reference.
- Any other GPU: FlexAttention, every other op on its reference. Off the GPU: every reference.

``PRAXIS_SERVING=reference`` (read by :func:`configure`) serves every op on its reference, for
accuracy comparisons.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable

import torch

from .runtime import ops, settings

SERVING_ENV = "PRAXIS_SERVING"
# The tuning profile of each GPU family (tuning/<name>.py).
PROFILES = {120: "rtx_pro_6000", 121: "rtx_pro_6000"}


def _register_all() -> None:
    """Import every module that registers ops or declares switches."""
    from .components import action_expert, layers, transformer  # noqa: F401
    from .kernels import attn_gate, qk_rope_norm, swiglu, vae_fused  # noqa: F401
    from .ops import components  # noqa: F401
    from .ops import dense_linear, expert_rope_norm, modulate, moe, norms, window_attention  # noqa: F401


def sm120_ops() -> dict[str, str]:
    """The implementations the optimization run serves on SM120."""
    from .ops.norms import SERVING as norm_ops

    return {
        "praxis.window_attention": "fa2",
        "praxis.window_attention_many": "streams",
        "praxis.window_attention_rows": "fa2",
        "praxis.window_attention_rows_many": "streams",
        "praxis.window_attention_gated": "sk",
        "praxis.window_attention_rows_gated": "sk",
        "praxis.window_attention_many_gated": "streams",
        "praxis.window_attention_rows_many_gated": "streams",
        "praxis.moe_route": "fused",
        "praxis.moe_experts": "cuda",
        "praxis.shared_expert": "fused",
        "praxis.dense_swiglu": "gemm_fused",
        "praxis.dense_linear": "lt_pinned",
        "praxis.dense_matmul": "lt_pinned",
        "praxis.expert_adaln_scales": "lt_concat",
        "praxis.decoder_mod_rows": "packed",
        "praxis.modulate_rows": "triton",
        "praxis.decoder_block_modulation": "triton",
        "praxis.decoder_block_entry": "cuda",
        "praxis.qk_rope_norm": "triton",
        "praxis.attn_gate_merge": "triton",
        "praxis.expert_qk_rope_norm": "triton",
        "praxis.expert_attention": "triton",
        "praxis.vae_encode": "fused",
        "praxis.vae_decode": "fused",
        **norm_ops,
    }


def serving_ops(device: torch.device, *, moe_dims: tuple[int, int, int, int] | None = None) -> dict[str, str]:
    """The implementation each op serves on ``device`` (ops not named serve their reference).

    Args:
        device: The pipeline's device.
        moe_dims: The routed experts' ``(experts, dim, hidden, top_k)``, which decide whether the
            trtllm-gen runner serves them on SM100 / SM103.
    """
    if device.type != "cuda" or os.environ.get(SERVING_ENV, "") == "reference":
        return {}
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    if sm in PROFILES:
        return sm120_ops()
    choice = {"praxis.window_attention": "flex"}
    if sm in (100, 103) and moe_dims is not None:
        from .ops import moe_trtllm_gen

        experts, dim, hidden, top_k = moe_dims
        banks = torch.empty(experts, dim, 2 * hidden, device="meta")
        if moe_trtllm_gen._tiles_fit(banks) and moe_trtllm_gen._routes(experts, top_k):
            choice["praxis.moe_experts"] = "trtllm_gen"
    return choice


def configure(
    device: torch.device,
    *,
    moe_dims: tuple[int, int, int, int] | None = None,
    attention_backend: str | None = None,
) -> str:
    """Select the served ops and apply the GPU's tuning profile, before the model is built or loaded.

    Every op of the target is first reset to its reference and every switch to its default, so a
    second pipeline in the process configures from the same state. Returns a one-line summary.
    """
    _register_all()
    names = [n for n in ops.registered() if n.startswith("praxis.")]
    ops.select({n: "reference" for n in names})
    settings.apply(_DEFAULTS)
    choice = serving_ops(device, moe_dims=moe_dims)
    ops.select(choice)
    from .ops import window_attention

    window_attention.FLEX_BACKEND[0] = attention_backend or "flash"
    profile = None
    if device.type == "cuda" and choice.get("praxis.moe_experts") == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        profile = PROFILES.get(major * 10 + minor)
        if profile is not None:
            settings.apply_profile(profile)
    order = None
    if device.type == "cuda" and choice.get("praxis.moe_experts") == "cuda":
        # the fused norm chains sum squares in the running torch's F.rms_norm order, found here once (eager,
        # never first inside a graph capture); with no matching order they serve their references
        from .kernels.rms_norm import torch_order

        with torch.cuda.device(device):
            order = torch_order(device)
    threads = int(settings.CPU_THREADS)
    if threads > 0:
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        torch.set_num_threads(max(1, min(threads, affinity)))
    served = sorted(f"{n.removeprefix('praxis.')}={i}" for n, i in choice.items())
    norms = f"; norm order {order or 'none (references)'}" if profile is not None else ""
    return f"profile {profile or 'none'}{norms}; ops {', '.join(served) or 'all reference'}"


def make_velocity(transformer) -> Callable:
    """The DiT velocity of a window. With PRAXIS_BATCH_GUIDANCE (read per call) it also batches a
    guided step's two passes (``velocity.pair``); with PRAXIS_ENCODER_ROW_CACHE the batched passes keep
    the encoder's rows of the call's first step for its later steps (an exact memo per call and pass,
    dropped when the call's sampling ends)."""
    from .policy.episode import dit_velocity

    def velocity(window):
        batched = bool(settings.PRAXIS_BATCH_GUIDANCE)
        # One memo per window (this call): the action expert's text_proj of the global tokens runs
        # once per text and is read by the window's later passes; never shared across calls.
        memo: dict = {}
        rows_memo = {} if batched and bool(settings.PRAXIS_ENCODER_ROW_CACHE) else None
        forward = functools.partial(transformer, expert_memo=memo, encoder_memo=rows_memo)
        pair = (
            functools.partial(transformer.forward_pair, expert_memo=memo, encoder_memo=rows_memo)
            if batched
            else None
        )
        return dit_velocity(forward, window, pair_forward=pair)

    return velocity


def _calls(episode_factory, rig, sampler, *, need_video: bool = True):
    """A first and a later call of a new episode; returns the later call's result."""
    episode = episode_factory()
    result = None
    for step, stack in ((0, 1), (1, 25)):
        with episode.call():
            result = episode.run(rig.warmup_obs(step=step, stack=stack), sampler, need_video=need_video)
    return episode, result


def warmup(*, transformer, vae, episode_factory, rig, sampler, device: torch.device, log=print) -> None:
    """Run the served window layouts before serving: their kernels build, the dense GEMM shapes they issue
    are tuned (each pin kept only where torch.equal to the reference GEMM), and each live-window geometry is
    proven bitwise against the whole window (fail closed). With every switch off this is the PR's warmup:
    a first and a later call."""
    from .ops import dense_linear

    cuda = device.type == "cuda"
    with dense_linear.recording() as dense_shapes, dense_linear.recording_rows() as row_shapes, \
            dense_linear.recording_windows() as text_windows:
        episode, result = _calls(episode_factory, rig, sampler)
        if settings.PRAXIS_VAE_RING or settings.PRAXIS_VAE_CUTLASS_CONV or ops.selected("praxis.vae_decode") != "reference":
            # the VAE decoder's kernels build and its first-sight checks run here, not in a served call
            episode.decode_video(result)
            if settings.PRAXIS_VAE_RING:
                # a decode's rings are allocated in its third pass: the second decode meets every window offset
                episode.decode_video(result)
        if settings.PRAXIS_SKIP_DEAD_VIDEO:
            # the guided-only last step of action-only calls
            _calls(episode_factory, rig, sampler, need_video=False)
        dec = transformer.backbone.decoder
        if settings.PRAXIS_SKIP_DEAD_CONTEXT and cuda and dec.dead_context_route_sizes:
            # the decoder's live window engages once the whole window's router split is settled (host
            # sync, warmup only); the later calls run again on it so its shapes are recorded and built here
            dec.settle_dead_context_routes()
            _calls(episode_factory, rig, sampler)
            if settings.PRAXIS_SKIP_DEAD_VIDEO:
                _calls(episode_factory, rig, sampler, need_video=False)
    _log_live_windows(log)
    if settings.PRAXIS_DECODER_PAIR_OUTPROJ and transformer.backbone.decoder.pair_outproj_pending:
        transformer.backbone.decoder.prove_pair_outproj()
    if settings.PRAXIS_SKIP_DEAD_CONTEXT and cuda:
        transformer.backbone.decoder.settle_dead_context_routes()
    if settings.PRAXIS_LT_PINNED and cuda and dense_shapes:
        torch.cuda.synchronize(device)
        dense_linear.tune(dense_shapes)
        if settings.PRAXIS_LT_TEXT_SPAN and text_windows:
            dense_linear.tune_span(dense_shapes, text_windows)
    if settings.PRAXIS_LT_PINNED and settings.PRAXIS_EXPERT_ADALN_BATCHED and cuda:
        torch.cuda.synchronize(device)
        dense_linear.tune_concat()
    if settings.PRAXIS_LT_PINNED and settings.PRAXIS_ROWS_GEMM_PINNED and cuda and row_shapes:
        torch.cuda.synchronize(device)
        dense_linear.tune_rows(row_shapes)
        if settings.PRAXIS_EXPERT_LIVE_KV and settings.PRAXIS_ENCODER_LIVE_ROWS:
            # the action expert's live-kv path engages only with the row pins tuned just above
            for need_video in (True, False) if settings.PRAXIS_SKIP_DEAD_VIDEO else (True,):
                _calls(episode_factory, rig, sampler, need_video=need_video)
    if cuda and settings.PRAXIS_VAE_ENC_GRAPH:
        from .kernels import vae_fused

        vae_fused.build_encode_graphs(vae, settings.PRAXIS_VAE_ENC_GRAPH)
    if cuda:
        torch.cuda.synchronize(device)


def _log_live_windows(log) -> None:
    """Whether each live-window gate table holds under the current selection, naming every mismatching op,
    so a served-implementation change cannot silently disable a live-window path."""
    if not (settings.PRAXIS_SKIP_DEAD_CONTEXT or settings.PRAXIS_ENCODER_LIVE_ROWS or settings.PRAXIS_ENCODER_ROW_CACHE):
        return
    from .components.layers import (
        DEAD_CONTEXT_SERVED_OPS,
        LAST_BLOCK_LIVE_SERVED_OPS,
        ROWS_SERVED_OPS,
        served_mismatches,
    )

    for which, table in (("encoder rows", ROWS_SERVED_OPS), ("decoder live window", DEAD_CONTEXT_SERVED_OPS),
                         ("encoder last block", LAST_BLOCK_LIVE_SERVED_OPS)):
        bad = served_mismatches(table)
        log(f"Praxis-1: {which} path {'served' if not bad else 'NOT served'}")
        for name, impls, sel in bad:
            log(f"Praxis-1:   {name} needs {'/'.join(impls)}, selected {sel}")


_register_all()
_DEFAULTS = settings.snapshot()
