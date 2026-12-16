# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from TensorRT-LLM PR #24083 (praxis/ops/moe.py), itself adapted from
# runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Sigmoid-routed mixture of experts with a shared expert, as three ops.

  praxis.moe_route     float32 logits, sigmoid scores, a float32 selection bias that changes which
                       top_k experts are picked but not their weights; picked scores normalized to
                       sum to one and rounded to the activation dtype
  praxis.moe_experts   weighted sum of the picked experts' SwiGLU outputs over the served banks
                       (pack_banks: fc1 [E, 2H, C] up|gate, fc2 [E, C, H]); the reference loops over
                       the experts with a host sync per layer; "flashinfer" = CUTLASS fused MoE
  praxis.shared_expert the always-on SwiGLU expert, rounding after every op as eager torch does;
                       "fused" = the same two GEMMs with silu(gate) * up in one launch (bitwise)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..runtime import ops, settings

from . import dense_linear as _dense_linear  # noqa: F401  (registers praxis.dense_matmul)

# Pinned CUTLASS fused-MoE tactics for the "flashinfer" implementation, by token count:
# {"flashinfer": "<version the indices were measured on>", "by_tokens": ((max_T or None, (gemm1, gemm2)), ...)}
# with FlashInfer's absolute tactic indices (profile_ids). The first entry with T <= max_T (None: any T)
# applies. Empty, another FlashInfer version or no matching entry: FlashInfer's own choice (the default
# tactic outside its autotuner). A tile choice keeps each output's K order (no split-K): bitwise equal.
settings.declare("PRAXIS_MOE_TACTICS", {})
# The shared expert of moe_feed_forward_many on the MoE's own side stream, by the layer-step's total rows
# T: ((lo, hi or None, mode), ...), the first entry with lo <= T <= hi applies; empty or no entry: main's
# serial launches. "C": the router, then the shared expert on the side stream beside praxis.moe_experts'
# prepare + fc1, the launching stream joining just before the first kernel that reads the residual;
# "D": the shared expert forked before the router (beside router + prepare + fc1). Scheduling only: the
# same kernels on the same inputs (bitwise main's outputs).
settings.declare("PRAXIS_MOE_SIDE_STREAM", ())


@ops.op("praxis.moe_route")
def route_sigmoid_topk(tokens: Tensor, router_weight: Tensor, expert_bias: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    """int64 expert ids [T, top_k] (descending biased score) and their normalized scores [T, top_k]."""
    logits = F.linear(tokens.float(), router_weight.float())
    scores = torch.sigmoid(logits)
    _, top_idx = torch.topk(scores + expert_bias, top_k, dim=-1)
    picked = scores.gather(dim=-1, index=top_idx)
    return top_idx, (picked / picked.sum(dim=-1, keepdim=True)).to(tokens.dtype)


_ROUTE_EXT = None


def _route_ext():
    """The fused router extension (csrc/moe_route.cu), built without fast math."""
    global _ROUTE_EXT
    if _ROUTE_EXT is None:
        from pathlib import Path

        from ..runtime.extension import load_extension
        _ROUTE_EXT = load_extension("praxis_moe_route", ["moe_route.cu"], Path(__file__).resolve().parents[1] / "csrc",
                                    cuda_flags=("-O3",))
    return _ROUTE_EXT


def route_config(num_tokens: int, nsplit: int) -> int:
    """The partial kernel's tile (every tile gives the same bits); measured in
    experiments/czeo/moe_route/bench_route.py --mode diag."""
    return 1 if num_tokens <= 2048 else 0


def partial2_config(num_tokens: int, nsplit: int) -> int:
    """ext.partials2's tile, the served partial kernel (every tile gives the same bits); measured in
    experiments/czeo/moe_route43/bench.py --mode tune (job 740): 64 x 8 x 4 tiles on 256 threads at few
    splits (T 1279 / 2567 / 8740 / 17480: 9 / 8 / 5 / 5 splits), 64 x 8 x 8 on 128 threads at many
    (1288 / 3463 / 4372 / 6935: 20 / 10 / 12 / 16). PRAXIS_ROUTE_P2_TILES ((rows_lo, rows_hi, nsplit, cfg),
    ...; idea 234) overrides it per served (rows, nsplit) band (host-only lookup)."""
    for lo, hi, ns, cfg in settings.PRAXIS_ROUTE_P2_TILES:
        if ns == nsplit and lo <= num_tokens <= hi:
            return int(cfg)
    return 4 if nsplit <= 9 else 2


def _partials(ext, tokens: Tensor, router_weight: Tensor, ks: int, config: int | None) -> Tensor:
    cfg = partial2_config(tokens.shape[0], -(-tokens.shape[1] // ks)) if config is None else config
    return ext.partials2(tokens, router_weight, ks, cfg)


# (T, C) -> cuBLAS's split size for F.linear(fp32 [T, C], fp32 [128, C]), or None when no split
# size reproduces it (then cuBLAS computes the logits and the fused epilogue does the rest).
_KSPLIT: dict[tuple[int, int, int], int | None] = {}


def _candidate_ksplits(dim: int) -> list[int]:
    """Split sizes of a CUTLASS split-K over `dim` into s slices: round_up(ceil(dim / s), 32)."""
    seen, out = set(), []
    for s in (20, 9, 7, 10, 8, *range(1, 97)):
        ks = -(-(-(-dim // s)) // 32) * 32
        if ks not in seen and ks <= dim:
            seen.add(ks)
            out.append(ks)
    return out


_PENDING: dict[tuple[int, int, int], tuple[list[int], Tensor, "torch.cuda.Event"]] = {}
PENDING = "pending"
_PROBE_ROWS = 256


def _launch_probe(num_tokens: int, dim: int, device: torch.device):
    """Enqueues, without a host sync, the comparison of every candidate split's partials with
    cuBLAS's fp32 router GEMM at this token count on seeded random inputs: cuBLAS's split choice
    depends on the shape, its per-row order does not, so the first and last _PROBE_ROWS rows (the
    edge tile included) are compared. Results land in pinned host memory behind an event."""
    ext = _route_ext()
    g = torch.Generator(device=device).manual_seed(1234)
    x = torch.randn(num_tokens, dim, generator=g, device=device).to(torch.bfloat16)
    w = (torch.randn(128, dim, generator=g, device=device) * 0.02).to(torch.bfloat16)
    zero = torch.zeros(128, device=device)
    ref = F.linear(x.float(), w.float())
    if num_tokens > 2 * _PROBE_ROWS:
        x = torch.cat([x[:_PROBE_ROWS], x[-_PROBE_ROWS:]])
        ref = torch.cat([ref[:_PROBE_ROWS], ref[-_PROBE_ROWS:]])
    kss = _candidate_ksplits(dim)
    # the served partial kernel, at the tile the served T takes
    cfg = lambda ks: partial2_config(num_tokens, -(-dim // ks))   # noqa: E731
    oks = [(ext.epilogue(_partials(ext, x, w, ks, cfg(ks)), zero, 1.0, False, False, True)[4] == ref).all()
           for ks in kss]
    out = torch.empty(len(kss), dtype=torch.bool, pin_memory=True)
    out.copy_(torch.stack(oks), non_blocking=True)
    event = torch.cuda.Event()
    event.record()
    return kss, out, event


def cublas_ksplit(num_tokens: int, dim: int, device: torch.device, wait: bool = True) -> int | None | str:
    """The split size whose sequential partials reproduce cuBLAS's fp32 router GEMM bitwise at this
    token count (found once per shape and process; random logits differ in most places under any
    other order), or None when none does. wait=False (serving): never syncs; while the probe for a
    new shape is still in flight returns PENDING (the caller takes cuBLAS's own logits, the same bits)."""
    key = (num_tokens, dim, device.index or 0)
    if key in _KSPLIT:
        return _KSPLIT[key]
    if key not in _PENDING:
        _PENDING[key] = _launch_probe(num_tokens, dim, device)
    kss, out, event = _PENDING[key]
    if wait:
        event.synchronize()
    elif not event.query():
        return PENDING
    _KSPLIT[key] = next((ks for ks, ok in zip(kss, out.tolist()) if ok), None)
    del _PENDING[key]
    return _KSPLIT[key]


def fused_route_supported(tokens: Tensor, router_weight: Tensor, expert_bias: Tensor, top_k: int) -> bool:
    return (tokens.is_cuda and tokens.dtype == torch.bfloat16 and tokens.dim() == 2 and top_k == 8
            and router_weight.dtype == torch.bfloat16 and tuple(router_weight.shape) == (128, tokens.shape[1])
            and tokens.shape[1] % 32 == 0 and expert_bias.dtype == torch.float32 and expert_bias.numel() == 128)


def route_fused_raw(tokens: Tensor, router_weight: Tensor, expert_bias: Tensor, *, scale: float = 1.0,
                    want_ref: bool = True, want_scaled: bool = False, want_logits: bool = False,
                    config: int | None = None, ksplit: int | None | str = "cublas"):
    """[ids int32, ids int64 | None, weights bf16 | None, float(weights) * scale | None, logits | None].
    ksplit "cublas": cuBLAS's split for this shape (probed once, asynchronously; cuBLAS's own logits
    until the probe lands); None: cuBLAS's own logits. Both give the reference's bits."""
    ext = _route_ext()
    tokens = tokens if tokens.is_contiguous() and tokens.data_ptr() % 16 == 0 else tokens.contiguous()
    router_weight = router_weight.contiguous()
    num_tokens, dim = tokens.shape
    ks = cublas_ksplit(num_tokens, dim, tokens.device, wait=False) if ksplit == "cublas" else ksplit
    if ks is None or ks == PENDING:
        part = F.linear(tokens.float(), router_weight.float()).unsqueeze(0)   # the reference's logits
    else:
        part = _partials(ext, tokens, router_weight, ks, config)   # config: ext.partials2's tile
    return ext.epilogue(part, expert_bias.contiguous(), float(scale), want_ref, want_scaled, want_logits)


def grouped_config(sizes: list[int], kss: list[int]) -> int:
    """ext.route_grouped's partial tile (every tile gives the same bits); measured in
    experiments/czeo/route_grouped179/bench.py."""
    return GROUPED_CONFIG


GROUPED_CONFIG = 11   # job 2680, first-call pair (1288 / ks 160, 1279 / ks 352): 51.2 us vs main's per-set 64.0
GROUPED_ORDER_BY_KS = True   # longest split's items first: 52 vs 56-71 us in sequential order (job 2680)


def route_grouped_raw(tokens: Tensor, sizes: list[int], kss: list[int], router_weight: Tensor, expert_bias: Tensor, *,
                      scale: float = 1.0, want_ref: bool = True, want_scaled: bool = False, want_logits: bool = False,
                      config: int | None = None, order_by_ks: bool | None = None):
    """route_fused_raw of each set (sizes, rows one after the other in ``tokens``) with its own resolved split
    kss[i], concatenated, in two launches (idea 179): bitwise the per-set calls + torch.cat (any tile, any
    item order)."""
    ext = _route_ext()
    tokens = tokens if tokens.is_contiguous() and tokens.data_ptr() % 16 == 0 else tokens.contiguous()
    cfg = grouped_config(sizes, kss) if config is None else config
    order = GROUPED_ORDER_BY_KS if order_by_ks is None else order_by_ks
    return ext.route_grouped(tokens, router_weight.contiguous(), expert_bias.contiguous(), [int(s) for s in sizes],
                             [int(k) for k in kss], float(scale), int(cfg), want_ref, want_scaled, want_logits,
                             bool(order))


@ops.implement("praxis.moe_route", "fused")
def route_sigmoid_topk_fused(tokens: Tensor, router_weight: Tensor, expert_bias: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    """Two CUDA kernels: the fp32 logits as split-K FMA chains in cuBLAS's order for this shape (from
    the bf16 inputs, no fp32 copies), then their sum, the accurate sigmoid, bias, top-8 in
    torch.topk's set and order (ties included: its gather order and bitonic sort network), the
    normalization in torch.sum's order, bf16 round. Bitwise equal to the reference on
    CUDA; other shapes take the reference."""
    if not fused_route_supported(tokens, router_weight, expert_bias, top_k):
        return route_sigmoid_topk(tokens, router_weight, expert_bias, top_k)
    _, ids64, weights, _, _ = route_fused_raw(tokens, router_weight, expert_bias)
    return ids64, weights


def route_for_experts(hidden_states: Tensor, router_weight: Tensor, expert_bias: Tensor, top_k: int,
                      routed_scaling_factor: float) -> tuple[Tensor, Tensor]:
    """Expert ids and fp32 weights (normalized, bf16-rounded, times the scaling factor) as moe_experts
    reads them. With the fused route served and a fused experts op that converts the ids to int32
    (flashinfer, triton, cuda), one kernel writes them directly; otherwise the reference composition."""
    if (ops.selected("praxis.moe_route") == "fused"
            and ops.selected("praxis.moe_experts") in ("flashinfer", "triton", "cuda")
            and fused_route_supported(hidden_states, router_weight, expert_bias, top_k)):
        ids32, _, _, scaled, _ = route_fused_raw(hidden_states, router_weight, expert_bias,
                                                 scale=routed_scaling_factor, want_ref=False, want_scaled=True)
        return ids32, scaled
    topk_ids, topk_weights = ops.call("praxis.moe_route", hidden_states, router_weight, expert_bias, top_k)
    return topk_ids, topk_weights.float() * routed_scaling_factor


def pack_banks(gate_up: Tensor, down: Tensor) -> tuple[Tensor, Tensor]:
    """Checkpoint banks (gate|up [E, C, 2H], down [E, H, C]) -> the served layout, K-major as the
    CUTLASS grouped GEMMs read it: fc1 [E, 2H, C] (up rows, then gate rows), fc2 [E, C, H]."""
    num_experts, dim, two_hidden = gate_up.shape
    hidden = two_hidden // 2
    if two_hidden % 2 or tuple(down.shape) != (num_experts, hidden, dim):
        raise ValueError(f"expert banks gate_up {tuple(gate_up.shape)} and down {tuple(down.shape)} "
                         "are not [E, C, 2H] and [E, H, C]")
    fc1 = gate_up.new_empty(num_experts, two_hidden, dim)
    fc1[:, :hidden].copy_(gate_up[..., hidden:].transpose(1, 2))
    fc1[:, hidden:].copy_(gate_up[..., :hidden].transpose(1, 2))
    return fc1, down.transpose(1, 2).contiguous()


@ops.op("praxis.moe_experts")
def routed_experts(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                   residual: Tensor | None = None, skip: Tensor | None = None,
                   residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """[T, C] in tokens' dtype over the served banks (pack_banks). Rounds where a fused expert kernel
    does: the up|gate product and the activation to tokens' dtype; each down product (fp32 accumulate)
    times its fp32 weight once; the sum over the K picks in fp32. One expert at a time, with a host
    sync per layer (the reference, the PR's math). With `residual` (the shared expert's output, [T, C]
    in tokens' dtype) returns routed + residual, the eager add in tokens' dtype; with `skip` (the
    block's residual stream [T, C]) then skip + that, a second eager add (the block's x + ffn(h)).
    `residual_ready` (scheduling only, no effect on the numbers): a CUDA event `residual` is written
    behind on another stream; every implementation has the launching stream wait on it before it reads
    residual (this one: at entry)."""
    _wait_ready(tokens, residual_ready)
    routed = _routed_experts(tokens, topk_ids, topk_weights, fc1, fc2)
    return _add_skip(routed if residual is None else routed + residual, skip)


def _wait_ready(tokens: Tensor, ready) -> None:
    if ready is not None:
        torch.cuda.current_stream(tokens.device).wait_event(ready)


def _add_skip(out: Tensor, skip: Tensor | None) -> Tensor:
    return out if skip is None else skip + out


def _routed_experts(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    num_tokens, top_k = topk_ids.shape
    hidden = fc1.shape[1] // 2
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1, 1).float()
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=fc1.shape[0]).tolist()
    picks = tokens.new_empty(num_tokens * top_k, tokens.shape[-1])
    start = 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        slots = order[start: start + count]
        start += count
        up, gate = (tokens[slots // top_k] @ fc1[expert].T).split(hidden, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(tokens.dtype)
        out = act.float() @ fc2[expert].T.float()
        picks[slots] = (out * flat_weights[slots]).to(tokens.dtype)
    return picks.view(num_tokens, top_k, -1).float().sum(dim=1).to(tokens.dtype)


@ops.implement("praxis.moe_experts", "flashinfer")
def routed_experts_flashinfer(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                              residual: Tensor | None = None, skip: Tensor | None = None,
                              residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """FlashInfer's CUTLASS fused MoE (BF16 experts; SM80-style grouped GEMMs on SM120), no host sync.
    Deterministic finalize: the fused-finalize epilogue sums the picks with atomics."""
    if not tokens.is_cuda or tokens.dtype != torch.bfloat16:
        return routed_experts(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, residual_ready)
    _wait_ready(tokens, residual_ready)
    fn, kwargs = _flashinfer_moe()
    pid = moe_tactics(tokens.shape[0])
    if pid is not None:
        kwargs = {**kwargs, "profile_ids": list(pid)}
    out = fn(tokens.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
             fc1, fc2, tokens.dtype, quant_scales=[], **kwargs)
    out = out[0] if isinstance(out, (list, tuple)) else out   # FlashInfer 0.7.x returns [output]
    return _add_skip(out if residual is None else out + residual, skip)


@ops.implement("praxis.moe_experts", "triton")
def routed_experts_triton(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                          residual: Tensor | None = None, skip: Tensor | None = None,
                          residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """Triton grouped GEMMs (kernels/moe_triton.py): gather-A fc1 with SwiGLU in the
    epilogue, fc2 with the pick-weight epilogue scattered to the pick slots, a finalize that sums the
    picks in order in fp32 and adds `residual`, then `skip`, each as the eager bf16 add. No host sync,
    no atomics on outputs: bitwise reproducible."""
    # the kernels' tiles have no N / K masks: H a multiple of 128 (fc1 N tile, fc2 K), C of 256 (fc2 N
    # tile, finalize); other widths (e.g. check_praxis's tiny DiT, C 128, H 32) take the reference
    if (not tokens.is_cuda or tokens.dtype != torch.bfloat16 or fc1.shape[1] % 256
            or tokens.shape[-1] % 256):
        return routed_experts(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, residual_ready)
    _wait_ready(tokens, residual_ready)
    from ..kernels import moe_triton
    return moe_triton.moe_experts(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip=skip)


@ops.implement("praxis.moe_experts", "cuda")
def routed_experts_cuda(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                        residual: Tensor | None = None, skip: Tensor | None = None,
                        residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """The "triton" impl's fc1 / fc2 as SM120 CUDA mma.sync grouped GEMMs (csrc/moe_gemm.cu:
    128 x 256 tiles, mixed-M tail tiles, cp.async multistage), main's align and finalize (residual, then
    skip, each the eager bf16 add). Every output is the same k16 MMA chain and epilogue rounding as the
    Triton kernels: bitwise equal to "triton". Other widths (H not a multiple of 128, C of 256, more than
    256 experts) take the "triton" impl (which sends the tiny DiT's widths to the reference).
    `residual_ready`: waited on just before the first kernel that reads residual (after fc1)."""
    if (not tokens.is_cuda or tokens.dtype != torch.bfloat16 or (fc1.shape[1] // 2) % 128 or fc1.shape[1] % 2
            or tokens.shape[-1] % 256 or fc1.shape[0] > 256):
        return routed_experts_triton(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, residual_ready)
    from ..kernels import moe_cuda
    return moe_cuda.moe_experts(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip=skip,
                                residual_ready=residual_ready)


@ops.implement("praxis.moe_experts", "cutlass")
def routed_experts_cutlass(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                           residual: Tensor | None = None, skip: Tensor | None = None,
                           residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """TRT-LLM's CUTLASS fused MoE op (:mod:`.moe_cutlass`) over the served banks, whose layout it reads
    (fc1 ``[E, 2H, C]`` up rows then gate rows, fc2 ``[E, C, H]``); the SM120 family's path before the
    "cuda" kernels. Off the GPU or off bf16: the reference."""
    if not tokens.is_cuda or tokens.dtype != torch.bfloat16:
        return routed_experts(tokens, topk_ids, topk_weights, fc1, fc2, residual, skip, residual_ready)
    from . import moe_cutlass
    _wait_ready(tokens, residual_ready)
    out = moe_cutlass.routed_experts(tokens, topk_ids=topk_ids, topk_weights=topk_weights, fc1=fc1, fc2=fc2)
    return _add_skip(out if residual is None else out + residual, skip)


@ops.implement("praxis.moe_experts", "trtllm_gen")
def routed_experts_trtllm_gen(tokens: Tensor, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor,
                              residual: Tensor | None = None, skip: Tensor | None = None,
                              residual_ready: "torch.cuda.Event | None" = None) -> Tensor:
    """TRT-LLM's trtllm-gen BF16 MoE runner on SM100 / SM103 (:mod:`.moe_trtllm_gen`). Its banks are the
    runner's layout (``gemm1`` ``[E, C / 64, 2H, 64]``, ``gemm2`` ``[E, H / 64, C, 64]``), which
    :func:`repack_for_trtllm_gen` puts in the layer's ``fc1`` / ``fc2`` once after the weights load."""
    from . import moe_trtllm_gen
    _wait_ready(tokens, residual_ready)
    out = moe_trtllm_gen.routed_experts(tokens, topk_ids=topk_ids, topk_weights=topk_weights, gemm1=fc1, gemm2=fc2)
    return _add_skip(out if residual is None else out + residual, skip)


def served_to_checkpoint(fc1: Tensor, fc2: Tensor) -> tuple[Tensor, Tensor]:
    """Views of the served banks in the checkpoint layout: gate|up ``[E, C, 2H]`` is not contiguous, so it is a
    copy; down ``[E, H, C]`` is a transposed view."""
    hidden = fc1.shape[1] // 2
    gate_up = torch.cat([fc1[:, hidden:], fc1[:, :hidden]], dim=1).transpose(1, 2)
    return gate_up, fc2.transpose(1, 2)


@torch.no_grad()
def repack_for_trtllm_gen(fc1: Tensor, fc2: Tensor) -> tuple[Tensor, Tensor]:
    """The served banks in the trtllm-gen runner's layout, one expert at a time (the scratch is one expert's
    banks in the checkpoint layout)."""
    from . import moe_trtllm_gen
    out1 = out2 = None
    for expert in range(fc1.shape[0]):
        gate_up, down = served_to_checkpoint(fc1[expert: expert + 1], fc2[expert: expert + 1])
        g1, g2 = moe_trtllm_gen.pack(gate_up.contiguous(), down.contiguous())
        if out1 is None:
            out1 = g1.new_empty((fc1.shape[0],) + tuple(g1.shape[1:]))
            out2 = g2.new_empty((fc1.shape[0],) + tuple(g2.shape[1:]))
        out1[expert].copy_(g1[0])
        out2[expert].copy_(g2[0])
    return out1, out2


_FI = None
_TACTIC_LOG: dict[int, tuple | None] = {}


def _flashinfer_moe():
    global _FI
    if _FI is None:
        import inspect

        import flashinfer
        from flashinfer.fused_moe import cutlass_fused_moe
        params = inspect.signature(cutlass_fused_moe).parameters
        kwargs = {"use_fused_finalize": False} if "use_fused_finalize" in params else {}
        _FI = (cutlass_fused_moe, kwargs, getattr(flashinfer, "__version__", "?"), "profile_ids" in params)
    return _FI[:2]


def moe_tactics(num_tokens: int) -> tuple[int, int] | None:
    """The pinned (gemm1, gemm2) tactics for T tokens from settings.PRAXIS_MOE_TACTICS, or None
    (FlashInfer's own choice). Host-only (a table lookup on the shape); logs each T's choice once."""
    table = settings.PRAXIS_MOE_TACTICS
    pid = None
    if table:
        _flashinfer_moe()
        _, _, version, has_ids = _FI
        if has_ids and table.get("flashinfer") == version:
            for max_t, tactics in table.get("by_tokens", ()):
                if max_t is None or num_tokens <= max_t:
                    pid = (int(tactics[0]), int(tactics[1]))
                    break
    if num_tokens not in _TACTIC_LOG or _TACTIC_LOG[num_tokens] != pid:
        _TACTIC_LOG[num_tokens] = pid
        why = "" if pid is not None or not table else (
            f" (table for flashinfer {table.get('flashinfer')}, have {_FI[2]})")
        print(f"praxis.moe_experts: T={num_tokens} tactics {list(pid) if pid else 'flashinfer default'}{why}",
              flush=True)
    return pid


@ops.op("praxis.shared_expert")
def shared_expert(tokens: Tensor, gate_up: Tensor, down: Tensor, out: Tensor | None = None) -> Tensor:
    """`out` (optional, [T, C] contiguous): the down GEMM writes there (e.g. a row slice of a larger
    buffer), the same GEMM."""
    gate, up = (tokens @ gate_up).chunk(2, dim=-1)
    return _down(F.silu(gate) * up, down, out)


def _down(act: Tensor, down: Tensor, out: Tensor | None) -> Tensor:
    return act @ down if out is None else torch.matmul(act, down, out=out)


@ops.implement("praxis.shared_expert", "fused")
def shared_expert_fused(tokens: Tensor, gate_up: Tensor, down: Tensor, out: Tensor | None = None) -> Tensor:
    """The reference's two GEMMs, with F.silu(gate) * up as one launch that rounds where eager does
    (ops/silu_mul.py): bitwise equal to the reference. Both GEMMs as praxis.dense_matmul (``x @ w``; its
    served impl "lt_pinned" bitwise so)."""
    gu = ops.call("praxis.dense_matmul", tokens, gate_up)
    if not tokens.is_cuda:
        gate, up = gu.chunk(2, dim=-1)
        return _down(F.silu(gate) * up, down, out)
    from .silu_mul import silu_mul, supported
    if not supported(gu):
        gate, up = gu.chunk(2, dim=-1)
        return ops.call("praxis.dense_matmul", F.silu(gate) * up, down, out)
    return ops.call("praxis.dense_matmul", silu_mul(gu), down, out)


def moe_feed_forward(hidden_states: Tensor, *, router_weight: Tensor, expert_bias: Tensor, fc1: Tensor,
                     fc2: Tensor, shared_gate_up: Tensor, shared_down: Tensor, top_k: int,
                     routed_scaling_factor: float) -> Tensor:
    """The routed experts plus the shared expert for tokens [T, C]."""
    topk_ids, scaled = route_for_experts(hidden_states, router_weight, expert_bias, top_k, routed_scaling_factor)
    shared = ops.call("praxis.shared_expert", hidden_states, shared_gate_up, shared_down)
    # routed + shared (the add in the activation dtype), fused into the routed op's finalize
    return ops.call("praxis.moe_experts", hidden_states, topk_ids, scaled, fc1, fc2, residual=shared)


def moe_feed_forward_many(tokens: Tensor, sizes: list[int], *, router_weight: Tensor, expert_bias: Tensor,
                          fc1: Tensor, fc2: Tensor, shared_gate_up: Tensor, shared_down: Tensor, top_k: int,
                          routed_scaling_factor: float, skip: Tensor | None = None,
                          flat: bool = False, route_sizes: list[int] | None = None) -> list[Tensor] | Tensor:
    """:func:`moe_feed_forward` of the token sets that ``tokens`` [sum(sizes), C] holds one after the
    other (PRAXIS_BATCH_GUIDANCE: the guided and the unguided pass), with one routed-experts call over
    all of them, so the expert banks are read once. The routed experts are row-independent (each pick's
    GEMM row in the same K order, the picks summed in order, the residual added per row), so every set's
    output [T_i, C] equals its own :func:`moe_feed_forward`.

    The router and the shared expert (dense GEMMs, whose kernel choice depends on the row count) run as
    in :func:`moe_feed_forward` per set, except where one call over all rows gives the same bits:
      router  the fused router's per-row bits depend only on its split size, so when every set resolves
              to the same cuBLAS split (cublas_ksplit, probed per set's T, never for the sum) one call
              over all rows with that split; otherwise (probe in flight, no split, sets differ) per set
      shared  each set's down GEMM writes its rows of one [sum, C] buffer (no concatenation)
    ``skip`` ([sum(sizes), C], the block's residual stream): returns skip + ffn per set (the block's
    ``x + ffn(h)``, the same eager add) from the routed op's finalize. ``flat``: return the finalize's
    one [sum(sizes), C] buffer unsplit (set i's rows are its rows of that buffer).

    ``route_sizes`` (the encoder's span-rows step, components.layers.RowCache): set i holds some rows of
    a set of route_sizes[i] tokens; the fused router runs them with that whole set's cuBLAS split (a
    row's logits depend only on the split), so they get the whole set's routing row for row. Every
    split must be resolved (rows_route_ready). The shared and routed experts' rows do not depend on T
    (experiments/czeo/rows_count_check.py)."""
    sizes = [int(s) for s in sizes]
    sets = tokens.split(sizes)

    def route():
        if route_sizes is not None:
            return _route_rows(tokens, sets, route_sizes, router_weight, expert_bias, routed_scaling_factor, top_k)
        return _route_many(tokens, sets, router_weight, expert_bias, top_k, routed_scaling_factor)

    mode = side_stream_mode(tokens)
    if mode is None:
        ids, scaled = route()
        shared = tokens.new_empty(tokens.shape[0], shared_down.shape[-1])
        for h, rows in zip(sets, shared.split(sizes)):
            ops.call("praxis.shared_expert", h, shared_gate_up, shared_down, out=rows)
        out = ops.call("praxis.moe_experts", tokens, ids, scaled, fc1, fc2, residual=shared, skip=skip)
        return out if flat else list(out.split(sizes))
    # PRAXIS_MOE_SIDE_STREAM: the same launches, the shared expert's on the MoE side stream. Its output
    # buffer is allocated here (launching stream); its intermediates on the side stream. The launching
    # stream waits on `join` before the first kernel that reads `shared` (inside moe_experts), so
    # everything after this call (frees of tokens / shared included) is ordered after the side work.
    cur = torch.cuda.current_stream(tokens.device)
    side = _moe_stream(tokens.device)
    fork, join = _moe_events(tokens.device)
    shared = tokens.new_empty(tokens.shape[0], shared_down.shape[-1])
    if mode == "C":
        ids, scaled = route()
    fork.record(cur)
    side.wait_event(fork)
    with torch.cuda.stream(side):
        for h, rows in zip(sets, shared.split(sizes)):
            ops.call("praxis.shared_expert", h, shared_gate_up, shared_down, out=rows)
        join.record(side)
    if mode == "D":
        ids, scaled = route()
    out = ops.call("praxis.moe_experts", tokens, ids, scaled, fc1, fc2, residual=shared, skip=skip,
                   residual_ready=join)
    return out if flat else list(out.split(sizes))


_MOE_STREAMS: dict[int, "torch.cuda.Stream"] = {}
_MOE_EVENTS: dict[int, tuple["torch.cuda.Event", "torch.cuda.Event"]] = {}


def _dev_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _moe_stream(device: torch.device) -> "torch.cuda.Stream":
    """The MoE's own side stream, one per device, created once (default priority: measured faster than a
    high-priority one, experiments/czeo/moe_overlap/stage0.py)."""
    idx = _dev_index(device)
    s = _MOE_STREAMS.get(idx)
    if s is None:
        s = _MOE_STREAMS[idx] = torch.cuda.Stream(device=idx)
    return s


def _moe_events(device: torch.device) -> tuple["torch.cuda.Event", "torch.cuda.Event"]:
    """(fork, join), reused by every layer (each record is waited on before the next one is made)."""
    idx = _dev_index(device)
    ev = _MOE_EVENTS.get(idx)
    if ev is None:
        ev = _MOE_EVENTS[idx] = (torch.cuda.Event(), torch.cuda.Event())
    return ev


def side_stream_mode(tokens: Tensor) -> str | None:
    """PRAXIS_MOE_SIDE_STREAM's mode for this layer-step ("C", "D") or None (main's serial launches).
    Host-only: a table lookup on the row count."""
    table = settings.PRAXIS_MOE_SIDE_STREAM
    if not table or not tokens.is_cuda:
        return None
    T = tokens.shape[0]
    for lo, hi, mode in table:
        if lo <= T and (hi is None or T <= hi):
            return mode if mode in ("C", "D") else None
    return None


def rows_route_ready(route_sizes: list[int], dim: int, device: torch.device, probe: bool = False) -> bool:
    """Whether the fused router has a resolved cuBLAS split for every whole-set size (host-only: the
    probes' results; the probes themselves were launched by those sets' own routing). ``probe`` (the
    encoder's live window, idea 148, whose whole sets are never routed themselves): also start the probe
    of a size not seen yet and collect a landed one (cublas_ksplit with wait=False: no host sync)."""
    if probe:
        return all(isinstance(cublas_ksplit(int(t), int(dim), device, wait=False), int) for t in route_sizes)
    return all(isinstance(_KSPLIT.get((int(t), int(dim), device.index or 0)), int) for t in route_sizes)


def route_fused_applies(tokens: Tensor, router_weight: Tensor, expert_bias: Tensor, top_k: int) -> bool:
    """Whether route_for_experts takes the fused router for these tokens (host-side: the op selection and the
    shapes), i.e. whether a row's routing depends on a cuBLAS split of its set's size."""
    return (ops.selected("praxis.moe_route") == "fused"
            and ops.selected("praxis.moe_experts") in ("flashinfer", "triton", "cuda")
            and fused_route_supported(tokens, router_weight, expert_bias, top_k))


def _route_rows(tokens: Tensor, sets: list[Tensor], route_sizes: list[int], router_weight: Tensor,
                expert_bias: Tensor, routed_scaling_factor: float, top_k: int = 8) -> tuple[Tensor, Tensor]:
    """route_for_experts of rows of whole sets of route_sizes tokens: the fused router with each whole
    set's split, one call over all rows when the splits agree (as _route_many does for whole sets). A router the
    fused kernel does not take (route_fused_applies False: e.g. the tiny test DiT's 8 experts) routes the rows
    as _route_many does."""
    if not route_fused_applies(tokens, router_weight, expert_bias, top_k):
        return _route_many(tokens, sets, router_weight, expert_bias, top_k, routed_scaling_factor)
    dim = tokens.shape[1]
    kss = [_KSPLIT.get((int(t), dim, tokens.device.index or 0)) for t in route_sizes]
    if not all(isinstance(ks, int) for ks in kss):
        raise ValueError(f"router splits not resolved for {route_sizes}")
    if all(ks == kss[0] for ks in kss):
        ids32, _, _, scaled, _ = route_fused_raw(tokens, router_weight, expert_bias, scale=routed_scaling_factor,
                                                 want_ref=False, want_scaled=True, ksplit=kss[0])
        return ids32, scaled
    if len(sets) <= 4:   # splits differ: one grouped launch pair (bitwise the per-set calls + cat)
        ids32, _, _, scaled, _ = route_grouped_raw(tokens, [h.shape[0] for h in sets], kss, router_weight, expert_bias,
                                                   scale=routed_scaling_factor, want_ref=False, want_scaled=True)
        return ids32, scaled
    routes = [route_fused_raw(h, router_weight, expert_bias, scale=routed_scaling_factor, want_ref=False,
                              want_scaled=True, ksplit=ks) for h, ks in zip(sets, kss)]
    return torch.cat([r[0] for r in routes]), torch.cat([r[3] for r in routes])


def _route_many(tokens: Tensor, sets: list[Tensor], router_weight: Tensor, expert_bias: Tensor, top_k: int,
                routed_scaling_factor: float) -> tuple[Tensor, Tensor]:
    """route_for_experts of every set, concatenated: one fused router call over all rows when bitwise."""
    if (len(sets) > 1 and ops.selected("praxis.moe_route") == "fused"
            and ops.selected("praxis.moe_experts") in ("flashinfer", "triton", "cuda")
            and fused_route_supported(tokens, router_weight, expert_bias, top_k)):
        dim = tokens.shape[1]
        kss = [cublas_ksplit(h.shape[0], dim, tokens.device, wait=False) for h in sets]
        if isinstance(kss[0], int) and all(ks == kss[0] for ks in kss):
            ids32, _, _, scaled, _ = route_fused_raw(tokens, router_weight, expert_bias, scale=routed_scaling_factor,
                                                     want_ref=False, want_scaled=True, ksplit=kss[0])
            return ids32, scaled
        if all(isinstance(ks, int) for ks in kss) and len(sets) <= 4:   # resolved splits that differ: grouped
            ids32, _, _, scaled, _ = route_grouped_raw(tokens, [h.shape[0] for h in sets], kss, router_weight,
                                                       expert_bias, scale=routed_scaling_factor, want_ref=False,
                                                       want_scaled=True)
            return ids32, scaled
    routes = [route_for_experts(h, router_weight, expert_bias, top_k, routed_scaling_factor) for h in sets]
    return torch.cat([i for i, _ in routes]), torch.cat([s for _, s in routes])
