# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from TensorRT-LLM PR #24083 (praxis/ops/window_attention.py), itself adapted from
# runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Grouped-query attention over a chunk-causal window: op `praxis.window_attention`.

q [B, Hq, N, D], k / v [B, Hkv, N, D] and the WindowLayout of the N tokens; returns [B, Hq, N, D]
in q's dtype with the 1/sqrt(D) scale.

  reference  SDPA with the dense [N, N] window mask (any device)
  flex       compiled FlexAttention with the window's block mask (Triton kernel; 128x128 blocks)
  cudnn      decoder windows (no clean frames, registers only as globals): exact dense per-chunk
             decomposition on cuDNN SDPA, no mask; every other window runs flex
  fa2        served: decoder windows as cudnn; encoder windows (first and later call) as one
             FlashInfer FA2 batch-prefill launch over the layout's segments (page-size-1 kv
             indices, plan cached per layout, no per-N build); anything else flex
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from ..runtime import ops

from .window_layout import WindowLayout, window_block_mask, window_mask

# Window layouts per process are few (first or later call, per embodiment).
_MASK_CACHE_SIZE = 16
_Q_BLOCK_SIZE = 128


def _check_window(q: Tensor, layout: WindowLayout) -> None:
    if q.shape[2] != layout.num_tokens:
        raise ValueError(f"{q.shape[2]} queries for a window of {layout.num_tokens} tokens")


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def dense_mask(layout: WindowLayout, device: torch.device) -> Tensor:
    kinds, chunks = layout.kinds_and_chunks(device)
    return window_mask(kinds=kinds, chunks=chunks)


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def block_mask(layout: WindowLayout, device: torch.device, q_block_size: int = _Q_BLOCK_SIZE):
    kinds, chunks = layout.kinds_and_chunks(device)
    return window_block_mask(kinds=kinds, chunks=chunks, q_block_size=q_block_size)


@ops.op("praxis.window_attention")
def window_attention_ref(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> Tensor:
    """SDPA with the dense window mask; on CPU its math kernel (the CPU flash kernel SDPA picks by default
    returned wrong rows for a first-call window once ``torch.set_num_threads(1)`` and back had run in the
    process, with torch 2.15.0a0 of the 2026-12 TensorRT-LLM nightlies)."""
    _check_window(q, layout)
    mask = dense_mask(layout, q.device)[None, None]
    if q.device.type != "cpu":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


FlexBackend = Literal["flash", "triton"]
# The checkpoint's attention backend (``backbone.attention.backend``), which the "flex" implementation
# runs; Praxis1Pipeline sets it from the checkpoint (serving.configure).
FLEX_BACKEND: list[FlexBackend] = ["flash"]

# The CuTe flash kernel of FlexAttention runs the block mask on Hopper and datacenter Blackwell
# only: on SM120 its key tiles are 64 wide and it takes no block-sparse mask. Other architectures
# run the default Triton kernel.
_FLASH_MAJORS = (9, 10)
# Query rows per block of the block mask. The flash kernel on datacenter Blackwell computes two
# 128-row query tiles per CTA on a window, and its block-sparse mask must cover whole CTAs; the flash
# kernel on Hopper and the Triton kernel take 128-row blocks.
_FLASH_Q_BLOCK_SIZE = {10: 256}


@functools.cache
def _compiled_flex_attention() -> Callable[..., Tensor]:
    # One compiled callable for the process; each new sequence length compiles once more.
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention)


@functools.cache
def _upstream_fa4_available() -> bool:
    """Whether ``flash_attn.cute`` imports; FlexAttention's flash kernel imports it when it compiles.

    Importing it through TRT-LLM's loader first restores the CuTe DSL aliases that the pinned
    FlashAttention-4 and QuACK releases still read, so the flash kernel then compiles.
    """
    from tensorrt_llm._torch.cute_dsl_utils import load_flash_attn_cute_forward

    try:
        load_flash_attn_cute_forward()
    except (AttributeError, ImportError, OSError):
        return False
    return True


def _q_block_size(kernel_options: dict[str, str] | None, device: torch.device) -> int:
    if kernel_options is None:
        return _Q_BLOCK_SIZE
    return _FLASH_Q_BLOCK_SIZE.get(torch.cuda.get_device_capability(device)[0], _Q_BLOCK_SIZE)


def _flex_kernel_options(backend: FlexBackend, device: torch.device) -> dict[str, str] | None:
    if (
        backend == "flash"
        and torch.cuda.get_device_capability(device)[0] in _FLASH_MAJORS
        and _upstream_fa4_available()
    ):
        return {"BACKEND": "FLASH"}
    return None


@ops.implement("praxis.window_attention", "flex")
def window_attention_flex(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout,
                          *, flex_backend: FlexBackend | None = None) -> Tensor:
    """Compiled FlexAttention with the window's block mask, on the checkpoint's backend (``FLEX_BACKEND``):
    "flash", the CuTe flash kernel where the architecture and ``flash_attn.cute`` allow it, or "triton"."""
    # Below one query block FlexAttention lowers to its decode kernel, whose tiles do not divide the
    # 128 x 128 block mask; such windows (test sizes, never a served layout) take the reference.
    if q.device.type != "cuda" or layout.num_tokens < _Q_BLOCK_SIZE:
        return window_attention_ref(q, k, v, layout)
    _check_window(q, layout)
    kernel_options = _flex_kernel_options(flex_backend or FLEX_BACKEND[0], q.device)
    return _compiled_flex_attention()(
        q, k, v,
        block_mask=block_mask(layout, q.device, _q_block_size(kernel_options, q.device)),
        enable_gqa=True,
        kernel_options=kernel_options,
    )


def window_attention(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout,
                     *, flex_backend: FlexBackend = "flash") -> Tensor:
    """FlexAttention on CUDA, the reference elsewhere (the "flex" implementation with ``flex_backend``)."""
    return window_attention_flex(q, k, v, layout, flex_backend=flex_backend)


# The reference under the name the PR's callers use.
dense_window_attention = window_attention_ref


def _cudnn_sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # Pinned to cuDNN: if cuDNN rejects an input this raises instead of picking another kernel.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def _chunk_kv_index(layout: WindowLayout, device: torch.device) -> Tensor:
    """Key rows of ``[global | chunk c]`` for every chunk c, concatenated: ``[K * (G + C)]`` int64.
    Read-only, cached per layout like the block mask."""
    g, ct = layout.num_global, layout.chunk_frames * layout.tokens_per_frame
    glob = torch.arange(g, device=device)
    return torch.cat([torch.cat([glob, g + c * ct + torch.arange(ct, device=device)])
                      for c in range(layout.num_chunks)])


# Encoder windows carry the prompt's text in their globals (187 / 196 on DROID), so their N changes
# with the prompt, and cuDNN builds a graph (~47 ms, job 388) on every new N where flex takes ~6 ms:
# they stay on flex. Decoder windows have only the 4 registers, so their two Ns are fixed and the
# warmup's first and later call build both graphs.
_DENSE_MAX_GLOBAL = 64


def dense_supported(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> bool:
    """Windows without clean frames: a chunk's rows read [global | own chunk] and the global rows
    read the globals, so each chunk is dense attention with no mask. Decided on the layout and the
    tensors' metadata only (no tensor values, no host sync). Several sequences ``[B, ...]`` (the
    batched decoder pair, idea 105) only for one chunk, whose path is two SDPA calls on the whole
    batch; the K-chunk path gathers from ``k[0]`` / ``v[0]`` and keeps B = 1."""
    b = q.shape[0]
    # (without clean frames a window's chunk numbering, first_chunk, changes no key a row reads: the
    # decoder's live window, idea 170, is dense the same way)
    return (q.is_cuda and layout.num_clean_frames == 0
            and layout.num_global <= _DENSE_MAX_GLOBAL
            and q.dtype in (torch.bfloat16, torch.float16)
            and (b == 1 or layout.num_chunks == 1) and k.shape[0] == b and v.shape[0] == b
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1)


@ops.implement("praxis.window_attention", "cudnn")
def window_attention_cudnn(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> Tensor:
    """The window's exact dense per-chunk decomposition on cuDNN SDPA (no mask); every layout
    with clean frames (encoder later calls) runs window_attention_flex unchanged.

    One chunk: one call over the whole window, then the global rows (which read only the globals)
    are overwritten by their own call; flash rows are independent, so the overwrite is exact.
    K chunks: the chunk rows as a [K, Hq, C, D] view of q against [global | chunk c] keys gathered
    to [K, Hkv, G + C, D], one batched call, assembled with the global rows' call.
    """
    if not dense_supported(q, k, v, layout):
        return window_attention_flex(q, k, v, layout)
    _check_window(q, layout)
    g = layout.num_global
    if layout.num_chunks == 1:
        out = _cudnn_sdpa(q, k, v)
        if g:
            out[:, :, :g] = _cudnn_sdpa(q[:, :, :g], k[:, :, :g], v[:, :, :g])
        return out
    kc, ct = layout.num_chunks, layout.chunk_frames * layout.tokens_per_frame
    hq, hkv, d = q.shape[1], k.shape[1], q.shape[3]
    idx = _chunk_kv_index(layout, q.device)
    kb = k[0].index_select(1, idx).view(hkv, kc, g + ct, d).transpose(0, 1)
    vb = v[0].index_select(1, idx).view(hkv, kc, g + ct, v.shape[3]).transpose(0, 1)
    qb = q[0, :, g:].unflatten(1, (kc, ct)).transpose(0, 1)
    ob = _cudnn_sdpa(qb, kb, vb)
    out = q.new_empty(q.shape[:3] + (v.shape[3],))
    if g:
        out[:, :, :g] = _cudnn_sdpa(q[:, :, :g], k[:, :, :g], v[:, :, :g])
    out[0, :, g:].view(hq, kc, ct, v.shape[3]).copy_(ob.transpose(0, 1))
    return out


# ------------------------------------------------------------------------------------------------
# Encoder windows on FlashInfer's FA2 batch prefill (branch 39). One launch per window: every query
# segment of the layout is one request whose keys are the window's allowed rows, addressed through
# page-size-1 kv indices over main's head-major k / v (no gather, no mask, no assembly). The plan
# depends only on the layout, so it is built once per (layout, device) and reused (no plan() and no
# host work in later calls); split-KV is disabled, so every row is one fixed-order FA2 pass over its
# keys (bf16 in, fp32 scores / softmax / accumulation, P rounded to bf16 before PV, scale 1/sqrt(D)).

_FA2_FLOAT_WORKSPACE_BYTES = 128 << 20
_FA2_HEAD_DIMS = (64, 128, 256)


def window_segments(layout: WindowLayout) -> tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]:
    """The window as query segments in row order: ``(q_start, q_end, key ranges)``, each segment's
    rows reading exactly the (sorted, merged) key ranges of :func:`window_layout.may_read`. A live
    window (``layout.first_chunk`` > 0, idea 148) numbers its noised chunks from first_chunk: each
    segment reads the same keys in the same order as that segment of the whole window."""
    g, ct = layout.num_global, layout.chunk_frames * layout.tokens_per_frame
    kc, ncl = layout.num_chunks, layout.num_clean_frames // layout.chunk_frames
    c0 = layout.first_chunk
    cs = g + kc * ct   # first clean token
    segs = []
    if g:
        segs.append((0, g, [(0, g)]))
    for c in range(kc):        # noised chunk c0 + c: globals, clean chunks < c0 + c, its own noised chunk
        segs.append((g + c * ct, g + (c + 1) * ct,
                     [(0, g), (cs, cs + min(c0 + c, ncl) * ct), (g + c * ct, g + (c + 1) * ct)]))
    for j in range(ncl):       # clean chunk j: globals, clean chunks <= j
        segs.append((cs + j * ct, cs + (j + 1) * ct, [(0, g), (cs, cs + (j + 1) * ct)]))
    out = []
    for qs, qe, rngs in segs:
        merged: list[list[int]] = []
        for a, b in sorted(r for r in rngs if r[1] > r[0]):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out.append((qs, qe, tuple((a, b) for a, b in merged)))
    return tuple(out)


def _tile_order(plan_class: str) -> str:
    """The work-tile order of one class of cached FA2 plan ("rows" / "whole"): "interleave" when
    PRAXIS_FA2_TILE_ORDER names it, else FlashInfer's ("request"). Read at plan time only."""
    from ..runtime import settings as praxis_settings
    return "interleave" if plan_class in tuple(praxis_settings.PRAXIS_FA2_TILE_ORDER) else "request"


def _interleave_tiles(wrapper, qo_lens: list[int], kv_lens: list[int], num_qo_heads: int,
                      num_kv_heads: int) -> bool:
    """Permute a planned FA2 wrapper's work tiles to heavy / light interleaved order (idea 147).

    FlashInfer 0.7.3 batch prefill (split-KV off, no CUDA graph) launches grid
    (padded_batch_size, 1, num_kv_heads); CTA x reads request_indices[x], qo_tile_indices[x] and
    kv_tile_indices[x] (int32 arrays in the int workspace at the byte offsets of PrefillPlanInfo
    fields 4 / 5 / 6) and computes and writes only that tile. One permutation of the three arrays'
    first padded_batch_size entries changes which CTA runs a tile, never what it computes: bitwise.
    Order: tiles by key count descending (stable), then most, fewest, second most, second fewest...
    so consecutive CTAs pair a heavy and a light tile. Plan-time host work only (reads the plan's
    pinned host copy; no device sync). Returns whether the plan was permuted (tiles of one key
    count stay in FlashInfer's order)."""
    info = [int(x) for x in wrapper._plan_info]
    if len(info) != 15:
        raise RuntimeError(f"FA2 tile order: PrefillPlanInfo of {len(info)} fields (FlashInfer 0.7.3 has 15)")
    nb, cta_tile_q, cuda_graph, split_kv = info[0], info[3], info[13], info[14]
    if cuda_graph or split_kv:
        raise RuntimeError(f"FA2 tile order needs split_kv and cuda graph off: {info}")
    group = num_qo_heads // num_kv_heads
    if nb != sum(-(-q * group // cta_tile_q) for q in qo_lens):
        raise RuntimeError(f"FA2 tile order: padded_batch_size {nb} is not the plan's tile count")
    host = wrapper._pin_memory_int_workspace_buffer
    dev = wrapper._int_workspace_buffer
    arrays = [(host.narrow(0, info[i], 4 * nb).view(torch.int32), dev.narrow(0, info[i], 4 * nb).view(torch.int32))
              for i in (4, 5, 6)]
    req, qt, kt = (h.tolist() for h, _d in arrays)
    if any(kt) or sorted(zip(req, qt)) != sorted(set(zip(req, qt))):
        raise RuntimeError("FA2 tile order: unexpected tile arrays (kv tiles or repeated tiles)")
    keys = [kv_lens[r] for r in req]
    if len(set(keys)) < 2:
        return False
    by_keys = sorted(range(nb), key=lambda i: -keys[i])
    order, a, b = [], 0, nb - 1
    while a <= b:
        order.append(by_keys[a])
        a += 1
        if a <= b:
            order.append(by_keys[b])
            b -= 1
    perm = torch.tensor(order, dtype=torch.long)
    for h, d in arrays:
        d.copy_(h[perm].to(d.device), non_blocking=False)   # stream-ordered after plan()'s own upload
    return True


@functools.cache
def _fa2_float_workspace(device: torch.device) -> Tensor:
    # Shared by every cached plan: it holds only a run's temporaries, and runs are stream-ordered.
    return torch.empty(_FA2_FLOAT_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def _fa2_plan(layout: WindowLayout, device: torch.device, num_qo_heads: int, num_kv_heads: int,
              head_dim: int, dtype: torch.dtype, kv_layout: str = "HND", order: str = "request"):
    """The planned FA2 wrapper of one window (and its kv index buffer, kept alive with it).
    ``kv_layout`` ("HND" or "NHD") is the paged cache's layout; page size 1, so it changes only the
    kernel's address arithmetic. ``order`` "interleave": :func:`_interleave_tiles` (bitwise)."""
    import flashinfer   # pinned backend: an import or plan failure raises, nothing falls back
    qo, kv, idx = [0], [0], []
    for _qs, qe, rngs in window_segments(layout):
        qo.append(qe)
        idx.extend(torch.arange(a, b, dtype=torch.int32) for a, b in rngs)
        kv.append(kv[-1] + sum(b - a for a, b in rngs))
    indices = torch.cat(idx).to(device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_fa2_float_workspace(device), kv_layout=kv_layout,
                                                             backend="fa2")
    wrapper.plan(torch.tensor(qo, dtype=torch.int32), torch.tensor(kv, dtype=torch.int32), indices,
                 torch.ones(len(qo) - 1, dtype=torch.int32), num_qo_heads, num_kv_heads, head_dim, 1,
                 causal=False, sm_scale=head_dim ** -0.5, q_data_type=dtype, kv_data_type=dtype,
                 disable_split_kv=True)
    permuted = order == "interleave" and _interleave_tiles(
        wrapper, [qo[i + 1] - qo[i] for i in range(len(qo) - 1)], [kv[i + 1] - kv[i] for i in range(len(kv) - 1)],
        num_qo_heads, num_kv_heads)
    print(f"praxis.window_attention: fa2 plan N={layout.num_tokens} G={layout.num_global} "
          f"segments={len(qo) - 1} kv_rows={kv[-1]} kv_layout={kv_layout} tiles_interleaved={permuted}", flush=True)
    return wrapper, indices


def fa2_supported(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> bool:
    """Single-sequence bf16/fp16 windows with channel-contiguous q / k / v (any other strides, row
    slices of a larger buffer included). Layout and tensor metadata only (no values, no host sync)."""
    return (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
            and q.shape[0] == 1 and k.shape[0] == 1 and v.shape[0] == 1
            and q.shape[3] in _FA2_HEAD_DIMS and k.shape[3] == q.shape[3] and v.shape[3] == q.shape[3]
            and k.shape[1] == v.shape[1] and q.shape[1] % k.shape[1] == 0
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1)


# Tests / session checks: False makes GatedAttention keep main's head-major k on every window.
TOKEN_MAJOR_KV = [True]


def fa2_wants_token_major_kv(layout: WindowLayout, batch: int, num_heads: int, num_kv_heads: int,
                             head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether the served praxis.window_attention ("fa2") sends this window to FlashInfer FA2 (not the
    decoder's cuDNN path), where k stored token-major ``[1, N, Hkv, D]`` shares v's stride set and
    neither is copied (idea 100). Layout, shapes, dtypes and the op selection only (no tensor values,
    no host sync). A wrong answer costs only a copy: window_attention_fa2_encoder still takes any
    strides, and cuDNN any k."""
    if not TOKEN_MAJOR_KV[0]:
        return False
    if ops.selected("praxis.window_attention") != "fa2" or device.type != "cuda" or batch != 1:
        return False
    if dtype not in (torch.bfloat16, torch.float16) or head_dim not in _FA2_HEAD_DIMS or num_heads % num_kv_heads:
        return False
    dense = layout.num_clean_frames == 0 and layout.num_global <= _DENSE_MAX_GLOBAL
    return not dense


def _token_major_kv(k: Tensor, v: Tensor) -> bool:
    """k[0] / v[0] ``[Hkv, N, D]`` both head views of token-major ``[N, Hkv, D]`` storage, one stride set."""
    kh, vh = k[0], v[0]
    hkv, d = kh.shape[0], kh.shape[2]
    return kh.stride() == vh.stride() == (d, hkv * d, 1)


def window_attention_fa2_encoder(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> Tensor:
    """FA2 over the window's segments; returns [1, Hq, N, D] as a head view of a token-major buffer.
    k and v token-major with one stride set (qk_rope_norm's k_token_major beside the projection's v)
    run as an NHD page-size-1 cache, no copy; otherwise both go head-major (HND), copied if their
    strides differ."""
    _check_window(q, layout)
    n, hq, hkv, d = q.shape[2], q.shape[1], k.shape[1], q.shape[3]
    out = torch.empty(n, hq, d, dtype=q.dtype, device=q.device)
    if _token_major_kv(k, v):
        wrapper, _ = _fa2_plan(layout, q.device, hq, hkv, d, q.dtype, "NHD", _tile_order("whole"))
        # [N, Hkv, D] -> NHD pages [N, 1, Hkv, D], strides (Hkv * D, Hkv * D, D, 1) for both
        wrapper.run(q[0].transpose(0, 1), (k[0].transpose(0, 1).unsqueeze(1), v[0].transpose(0, 1).unsqueeze(1)),
                    out=out)
        return out.permute(1, 0, 2)[None]
    wrapper, _ = _fa2_plan(layout, q.device, hq, hkv, d, q.dtype, "HND", _tile_order("whole"))
    kh, vh = k[0], v[0]
    if kh.stride() != vh.stride():   # paged K and V share one stride set: v (token-major) to head-major
        kh, vh = kh.contiguous(), vh.contiguous()
    wrapper.run(q[0].transpose(0, 1), (kh.transpose(0, 1).unsqueeze(2), vh.transpose(0, 1).unsqueeze(2)), out=out)
    return out.permute(1, 0, 2)[None]


_DISPATCH_LOGGED: set = set()


def _log_dispatch(path: str, layout: WindowLayout, batch: int = 1) -> None:
    key = (path, layout, batch)
    if key not in _DISPATCH_LOGGED:
        _DISPATCH_LOGGED.add(key)
        print(f"praxis.window_attention: {path} for N={layout.num_tokens} G={layout.num_global} "
              f"chunks={layout.num_chunks} clean_frames={layout.num_clean_frames} B={batch}", flush=True)


@ops.implement("praxis.window_attention", "fa2")
def window_attention_fa2(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> Tensor:
    """Served dispatch: decoder windows (dense_supported) on window_attention_cudnn's dense per-chunk
    decomposition; every other window with fa2_supported metadata (the encoder's first-call
    [G | N0] and later-call [G | N0 | N1 | C0]) on FlashInfer FA2; anything else on flex."""
    if dense_supported(q, k, v, layout):
        _log_dispatch("cudnn", layout, q.shape[0])
        return window_attention_cudnn(q, k, v, layout)
    if fa2_supported(q, k, v, layout):
        if sk_serves(q, k, v, layout):
            _log_dispatch("stream-K", layout)
            return window_attention_sk_encoder(q, k, v, layout)
        _log_dispatch("fa2", layout)
        return window_attention_fa2_encoder(q, k, v, layout)
    _log_dispatch("flex", layout)
    return window_attention_flex(q, k, v, layout)


# ------------------------------------------------------------------------------------------------
# A row range of a window (idea 36: the encoder's step-2 noised rows, whose global and clean rows are
# the same as in step 1 and are kept): the queries of window rows [row_start, row_start + R) against
# the whole window's k / v. "fa2" plans only the window_segments requests that make up the range,
# each with exactly the kv index list of the whole window's plan, so every row runs the same FA2 pass
# over the same keys as in praxis.window_attention "fa2" (bitwise; experiments/czeo/rows_count_check.py).

@ops.op("praxis.window_attention_rows")
def window_attention_rows_ref(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int) -> Tensor:
    """q [B, Hq, R, D]: the queries of window rows [row_start, row_start + R); k / v [B, Hkv, N, D] of the
    whole window. Returns [B, Hq, R, D]: those rows of praxis.window_attention (the dense mask's rows)."""
    r = q.shape[2]
    if k.shape[2] != layout.num_tokens or row_start < 0 or row_start + r > layout.num_tokens:
        raise ValueError(f"rows [{row_start}, {row_start + r}) of a window of {layout.num_tokens} tokens")
    mask = dense_mask(layout, q.device).narrow(0, row_start, r)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None], enable_gqa=True)


def rows_segments(layout: WindowLayout, row_start: int, rows: int):
    """The window_segments that make up rows [row_start, row_start + rows) exactly, or None."""
    segs = tuple(s for s in window_segments(layout) if s[0] >= row_start and s[1] <= row_start + rows)
    if not segs or segs[0][0] != row_start or sum(qe - qs for qs, qe, _ in segs) != rows:
        return None
    return segs


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def _fa2_rows_plan(layout: WindowLayout, row_start: int, rows: int, device: torch.device, num_qo_heads: int,
                   num_kv_heads: int, head_dim: int, dtype: torch.dtype, order: str = "request"):
    """_fa2_plan of the requests of rows [row_start, row_start + rows) only (q offsets from row_start);
    ``order`` as _fa2_plan's."""
    import flashinfer
    segs = rows_segments(layout, row_start, rows)
    qo, kv, idx = [0], [0], []
    for _qs, qe, rngs in segs:
        qo.append(qe - row_start)
        idx.extend(torch.arange(a, b, dtype=torch.int32) for a, b in rngs)
        kv.append(kv[-1] + sum(b - a for a, b in rngs))
    indices = torch.cat(idx).to(device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_fa2_float_workspace(device), kv_layout="HND",
                                                             backend="fa2")
    wrapper.plan(torch.tensor(qo, dtype=torch.int32), torch.tensor(kv, dtype=torch.int32), indices,
                 torch.ones(len(qo) - 1, dtype=torch.int32), num_qo_heads, num_kv_heads, head_dim, 1,
                 causal=False, sm_scale=head_dim ** -0.5, q_data_type=dtype, kv_data_type=dtype,
                 disable_split_kv=True)
    permuted = order == "interleave" and _interleave_tiles(
        wrapper, [qo[i + 1] - qo[i] for i in range(len(qo) - 1)], [kv[i + 1] - kv[i] for i in range(len(kv) - 1)],
        num_qo_heads, num_kv_heads)
    print(f"praxis.window_attention_rows: fa2 plan N={layout.num_tokens} G={layout.num_global} "
          f"rows=[{row_start}, {row_start + rows}) segments={len(qo) - 1} kv_rows={kv[-1]} "
          f"tiles_interleaved={permuted}", flush=True)
    return wrapper, indices


def fa2_rows_supported(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int) -> bool:
    """fa2_supported windows that window_attention "fa2" runs on FA2 (not dense_supported), whose rows
    are whole segments. Layout and metadata only."""
    return (fa2_supported(q, k, v, layout) and not dense_supported(q, k, v, layout)
            and k.shape[2] == layout.num_tokens and rows_segments(layout, row_start, q.shape[2]) is not None)


@ops.implement("praxis.window_attention_rows", "fa2")
def window_attention_rows_fa2(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int) -> Tensor:
    """FA2 over the range's segments; [1, Hq, R, D] as a head view of a token-major buffer. Other inputs
    take the reference."""
    if not fa2_rows_supported(q, k, v, layout, row_start):
        return window_attention_rows_ref(q, k, v, layout, row_start)
    if sk_serves(q, k, v, layout):
        return window_attention_rows_sk(q, k, v, layout, row_start)
    r, hq, hkv, d = q.shape[2], q.shape[1], k.shape[1], q.shape[3]
    wrapper, _ = _fa2_rows_plan(layout, row_start, r, q.device, hq, hkv, d, q.dtype, _tile_order("rows"))
    kh, vh = k[0], v[0]
    if kh.stride() != vh.stride():
        kh, vh = kh.contiguous(), vh.contiguous()
    out = torch.empty(r, hq, d, dtype=q.dtype, device=q.device)
    wrapper.run(q[0].transpose(0, 1), (kh.transpose(0, 1).unsqueeze(2), vh.transpose(0, 1).unsqueeze(2)), out=out)
    return out.permute(1, 0, 2)[None]


# ------------------------------------------------------------------------------------------------
# Encoder windows on the stream-K kernel (idea 99; kernels/window_sk.py, csrc/window_sk.cu), selected per
# window class by PRAXIS_WINDOW_SK inside the served "fa2" impls. One persistent launch splits all tiles'
# 32-key iterations evenly over the SMs (split tiles merge fp32 partials in a fixed order: bitwise
# reproducible), so the 0.55 - 1.8 waves FA2's grid leaves are filled. The same math as FA2 in another
# order. The whole window runs one launch per noised chunk, exactly as praxis.window_attention_rows runs
# them (the same segments, the same schedules: row for row the same bits, so the row cache's step-2 rows
# equal step 1's, and a live window's chunk equals the whole window's: a launch's split points depend on
# every tile in it, idea 196), then the global and clean rows.

def _sk_class(layout: WindowLayout) -> str:
    return "later" if layout.num_clean_frames else "first"


def sk_serves(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> bool:
    """PRAXIS_WINDOW_SK names this window's class and the kernel takes the tensors (metadata only)."""
    from ..runtime import settings as praxis_settings
    classes = getattr(praxis_settings, "PRAXIS_WINDOW_SK", ())
    if not classes or _sk_class(layout) not in classes:
        return False
    from ..kernels import window_sk
    return window_sk.supported(q, k, v) and k.shape[2] == layout.num_tokens


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def sk_launches(layout: WindowLayout, row_start: int, rows: int):
    """The stream-K launches of rows [row_start, row_start + rows) (whole segments; idea 196):
    ``(chunks, rest)``. ``chunks``: one ``(offset, n, segments relative to offset)`` per noised chunk
    present, offset relative to row_start; each runs as its own launch over its rows only, so a chunk's
    schedule (and bits) depends on that chunk alone: the whole window's last chunk is bitwise the live
    window's (whose span holds that chunk only), and rows at the span equal the whole window's span rows.
    ``rest``: the other segments relative to row_start, one launch over all the rows. Geometry only
    (cached per layout, coach note 1495(B)); a segment straddling two chunks fails closed."""
    g, ct = layout.num_global, layout.chunk_frames * layout.tokens_per_frame
    nend = g + layout.frames * layout.tokens_per_frame
    segs = rows_segments(layout, row_start, rows)
    if segs is None:
        raise ValueError(f"rows [{row_start}, {row_start + rows}) are not whole segments of {layout}")
    groups: dict[int, list] = {}
    rest = []
    for qs, qe, rngs in segs:
        if g <= qs and qe <= nend:
            c = (qs - g) // ct
            if (qe - 1 - g) // ct != c:
                raise ValueError(f"segment [{qs}, {qe}) straddles noised chunks of {layout}")
            groups.setdefault(c, []).append((qs, qe, rngs))
        else:
            rest.append((qs - row_start, qe - row_start, rngs))
    chunks = []
    for c in sorted(groups):
        lo = max(g + c * ct, row_start)
        hi = min(g + (c + 1) * ct, row_start + rows)
        chunks.append((lo - row_start, hi - lo, tuple((qs - lo, qe - lo, r) for qs, qe, r in groups[c])))
    return tuple(chunks), tuple(rest)


# The one-launch grid's CTA order (idea 218 stage 0, job 2483): False, the chunk's CTAs then the rest's
# (faster at the first window: the rest's light tiles fill the chunk wave's idle slots and its tail); True,
# the rest's first. Speed only: the bits do not depend on it.
SK_ONE_LAUNCH_REST_FIRST = [False]


def _run_sk_one_launch(q: Tensor, k: Tensor, v: Tensor, out: Tensor, layout: WindowLayout, chunks, rest,
                       gate_logits: Tensor | None) -> bool:
    """Idea 218 (PRAXIS_SK_ONE_LAUNCH, the window classes it serves; read per call): one noised chunk plus a
    non-empty rest as ONE stream-K launch whose grid concatenates the two launches' own schedules
    (window_sk.schedule_concat): slot 0 the chunk's narrowed views, slot 1 the whole views for the rest, so
    every piece and merge is the two launches' (bitwise). False: not this window (class not named, K >= 2
    chunks, or no rest); the caller runs landing 96's launches."""
    from ..runtime import settings as praxis_settings
    classes = getattr(praxis_settings, "PRAXIS_SK_ONE_LAUNCH", ())
    if not classes or _sk_class(layout) not in classes or len(chunks) != 1 or not rest:
        return False
    from ..kernels import window_sk
    off, n, segs = chunks[0]
    subs = ((rest, 1), (segs, 0)) if SK_ONE_LAUNCH_REST_FIRST[0] else ((segs, 0), (rest, 1))
    gates = None if gate_logits is None else [gate_logits.narrow(1, off, n), gate_logits]
    window_sk.run_concat([q.narrow(2, off, n), q], [k, k], [v, v], [out.narrow(0, off, n), out], gates, subs)
    return True


def _run_sk_launches(q: Tensor, k: Tensor, v: Tensor, out: Tensor, layout: WindowLayout, row_start: int) -> None:
    from ..kernels import window_sk
    chunks, rest = sk_launches(layout, row_start, q.shape[2])
    if _run_sk_one_launch(q, k, v, out, layout, chunks, rest, None):
        return
    for off, n, segs in chunks:
        window_sk.run_segments([q.narrow(2, off, n)], [k], [v], (segs,), [out.narrow(0, off, n)])
    if rest:
        window_sk.run_segments([q], [k], [v], (rest,), [out])


def _run_sk_launches_gated(q: Tensor, k: Tensor, v: Tensor, out: Tensor, layout: WindowLayout, row_start: int,
                           gate_logits: Tensor | None) -> None:
    """_run_sk_launches (the same per-chunk launches, idea 196) with each launch's store gated by its rows'
    logits (idea 182; ``gate_logits`` [1, R, Hq] for q's rows). None: exactly _run_sk_launches."""
    if gate_logits is None:
        _run_sk_launches(q, k, v, out, layout, row_start)
        return
    from ..kernels import window_sk
    chunks, rest = sk_launches(layout, row_start, q.shape[2])
    if _run_sk_one_launch(q, k, v, out, layout, chunks, rest, gate_logits):
        return
    for off, n, segs in chunks:
        window_sk.run_segments([q.narrow(2, off, n)], [k], [v], (segs,), [out.narrow(0, off, n)],
                               [gate_logits.narrow(1, off, n)])
    if rest:
        window_sk.run_segments([q], [k], [v], (rest,), [out], [gate_logits])


def window_attention_sk_encoder(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout,
                                gate_logits: Tensor | None = None) -> Tensor:
    """The whole window on the stream-K kernel; [1, Hq, N, D] as a head view of a token-major buffer.
    Each noised chunk is its own launch (sk_launches), then the global and clean rows.
    With ``gate_logits`` [1, N, Hq] (idea 182) every launch gates its store: returns the merged
    [1, N, Hq * D] (bitwise praxis.attn_gate_merge "triton" of the ungated output)."""
    _check_window(q, layout)
    n, hq, d = q.shape[2], q.shape[1], q.shape[3]
    out = torch.empty(n, hq, d, dtype=q.dtype, device=q.device)
    _run_sk_launches_gated(q, k, v, out, layout, 0, gate_logits)
    if gate_logits is not None:
        return out.view(1, n, hq * d)
    return out.permute(1, 0, 2)[None]


def window_attention_rows_sk(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int,
                             gate_logits: Tensor | None = None) -> Tensor:
    """Rows [row_start, row_start + R) (whole segments) on the stream-K kernel; [1, Hq, R, D] as a head view
    of a token-major buffer. The same per-chunk launches as the whole window's (sk_launches): at the
    noised span, row for row the whole window's bits.
    With ``gate_logits`` [1, R, Hq] (the rows' logits; idea 182): the gated, merged [1, R, Hq * D]."""
    r, hq, d = q.shape[2], q.shape[1], q.shape[3]
    out = torch.empty(r, hq, d, dtype=q.dtype, device=q.device)
    _run_sk_launches_gated(q, k, v, out, layout, row_start, gate_logits)
    if gate_logits is not None:
        return out.view(1, r, hq * d)
    return out.permute(1, 0, 2)[None]


# ------------------------------------------------------------------------------------------------
# GatedAttention's attention + gate merge as one op (idea 182, PRAXIS_SK_GATE_EPILOGUE): on the stream-K
# encoder windows the kernel's bf16 store multiplies each output row by its head's bf16 sigmoid gate and
# writes the merged token-major [1, N, Hq * D] buffer out_proj reads (window_sk.cu gate_chunk: bitwise
# praxis.attn_gate_merge "triton" of the ungated SK output). Every other window, setting or selection
# runs the selected praxis.window_attention(_rows) then praxis.attn_gate_merge: main's composition.

def _sk_gate_on(attn_op: str) -> bool:
    """The setting is on and the attention / gate ops are the ones the fused store reproduces (host only)."""
    from ..runtime import settings as praxis_settings
    return (bool(getattr(praxis_settings, "PRAXIS_SK_GATE_EPILOGUE", False)) and ops.selected(attn_op) == "fa2"
            and ops.selected("praxis.attn_gate_merge") == "triton")


def sk_gate_serves(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, gate_logits: Tensor) -> bool:
    """window_attention "fa2" sends this window to the stream-K kernel and the gate is fusable (metadata)."""
    from ..kernels import window_sk
    return (_sk_gate_on("praxis.window_attention") and not dense_supported(q, k, v, layout)
            and fa2_supported(q, k, v, layout) and sk_serves(q, k, v, layout)
            and window_sk.gate_supported(gate_logits, q))


def sk_rows_gate_serves(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int,
                        gate_logits: Tensor) -> bool:
    """window_attention_rows "fa2" sends these rows to the stream-K kernel and the gate is fusable."""
    from ..kernels import window_sk
    return (_sk_gate_on("praxis.window_attention_rows") and fa2_rows_supported(q, k, v, layout, row_start)
            and sk_serves(q, k, v, layout) and window_sk.gate_supported(gate_logits, q))


@ops.op("praxis.window_attention_gated")
def window_attention_gated_ref(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, gate_logits: Tensor) -> Tensor:
    """praxis.attn_gate_merge(praxis.window_attention(q, k, v, layout), gate_logits): [1, N, Hq * D]."""
    from ..components.layers import attn_gate_merge_ref
    return attn_gate_merge_ref(window_attention_ref(q, k, v, layout), gate_logits)


@ops.implement("praxis.window_attention_gated", "sk")
def window_attention_gated_sk(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, gate_logits: Tensor) -> Tensor:
    if sk_gate_serves(q, k, v, layout, gate_logits):
        _log_dispatch("stream-K gated store", layout)
        return window_attention_sk_encoder(q, k, v, layout, gate_logits)
    return ops.call("praxis.attn_gate_merge", ops.call("praxis.window_attention", q, k, v, layout), gate_logits)


@ops.op("praxis.window_attention_rows_gated")
def window_attention_rows_gated_ref(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int,
                                    gate_logits: Tensor) -> Tensor:
    """praxis.attn_gate_merge(praxis.window_attention_rows(...), gate_logits): [1, R, Hq * D]."""
    from ..components.layers import attn_gate_merge_ref
    return attn_gate_merge_ref(window_attention_rows_ref(q, k, v, layout, row_start), gate_logits)


@ops.implement("praxis.window_attention_rows_gated", "sk")
def window_attention_rows_gated_sk(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, row_start: int,
                                   gate_logits: Tensor) -> Tensor:
    if sk_rows_gate_serves(q, k, v, layout, row_start, gate_logits):
        return window_attention_rows_sk(q, k, v, layout, row_start, gate_logits)
    return ops.call("praxis.attn_gate_merge", ops.call("praxis.window_attention_rows", q, k, v, layout, row_start),
                    gate_logits)


@ops.op("praxis.window_attention_many_gated")
def window_attention_many_gated_ref(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                    layouts: list[WindowLayout], gates: list[Tensor]) -> list[Tensor]:
    """praxis.window_attention_gated's reference per sequence."""
    return [window_attention_gated_ref(q, k, v, lay, g) for q, k, v, lay, g in zip(qs, ks, vs, layouts, gates)]


@ops.implement("praxis.window_attention_many_gated", "streams")
def window_attention_many_gated_streams(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                        layouts: list[WindowLayout], gates: list[Tensor]) -> list[Tensor]:
    """As praxis.window_attention_many "streams", each pass the selected praxis.window_attention_gated."""
    args = [(q, k, v, lay, g) for q, k, v, lay, g in zip(qs, ks, vs, layouts, gates)]
    return _pair_on_streams("praxis.window_attention_gated", qs, layouts, args)


@ops.op("praxis.window_attention_rows_many_gated")
def window_attention_rows_many_gated_ref(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                         layouts: list[WindowLayout], row_starts: list[int],
                                         gates: list[Tensor]) -> list[Tensor]:
    """praxis.window_attention_rows_gated's reference per sequence."""
    return [window_attention_rows_gated_ref(q, k, v, lay, s, g)
            for q, k, v, lay, s, g in zip(qs, ks, vs, layouts, row_starts, gates)]


@ops.implement("praxis.window_attention_rows_many_gated", "streams")
def window_attention_rows_many_gated_streams(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                             layouts: list[WindowLayout], row_starts: list[int],
                                             gates: list[Tensor]) -> list[Tensor]:
    """As praxis.window_attention_rows_many "streams", each pass the selected praxis.window_attention_rows_gated."""
    args = [(q, k, v, lay, s, g) for q, k, v, lay, s, g in zip(qs, ks, vs, layouts, row_starts, gates)]
    return _pair_on_streams("praxis.window_attention_rows_gated", qs, layouts, args)


def _pair_on_streams(name: str, qs: list[Tensor], layouts: list[WindowLayout], args: list[tuple]) -> list[Tensor]:
    """Op ``name`` per pass: pass 0 on the current stream, pass 1 on the side stream (fork / join, pass 1's
    output record_stream'd on the current one), as window_attention_many_streams; else in sequence."""
    if not streams_supported(qs, layouts):
        return [ops.call(name, *a) for a in args]
    cur = torch.cuda.current_stream(qs[0].device)
    side = _side_stream(qs[0].device)
    side.wait_stream(cur)
    out0 = ops.call(name, *args[0])
    with torch.cuda.stream(side):
        out1 = ops.call(name, *args[1])
    cur.wait_stream(side)
    out1.record_stream(cur)
    return [out0, out1]


@ops.op("praxis.window_attention_rows_many")
def window_attention_rows_many_ref(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                   layouts: list[WindowLayout], row_starts: list[int]) -> list[Tensor]:
    """praxis.window_attention_rows's reference per sequence."""
    return [window_attention_rows_ref(q, k, v, lay, s) for q, k, v, lay, s in zip(qs, ks, vs, layouts, row_starts)]


@ops.implement("praxis.window_attention_rows_many", "streams")
def window_attention_rows_many_streams(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                       layouts: list[WindowLayout], row_starts: list[int]) -> list[Tensor]:
    """As praxis.window_attention_many "streams": pass 0 on the current stream, pass 1 on the side
    stream, each the selected praxis.window_attention_rows call (bitwise the per-pass call's)."""
    if not streams_supported(qs, layouts):
        return [ops.call("praxis.window_attention_rows", q, k, v, lay, s)
                for q, k, v, lay, s in zip(qs, ks, vs, layouts, row_starts)]
    cur = torch.cuda.current_stream(qs[0].device)
    side = _side_stream(qs[0].device)
    side.wait_stream(cur)
    out0 = ops.call("praxis.window_attention_rows", qs[0], ks[0], vs[0], layouts[0], row_starts[0])
    with torch.cuda.stream(side):
        out1 = ops.call("praxis.window_attention_rows", qs[1], ks[1], vs[1], layouts[1], row_starts[1])
    cur.wait_stream(side)
    out1.record_stream(cur)
    return [out0, out1]


# ------------------------------------------------------------------------------------------------
# The guided and unguided passes' window attention of one block, issued together (idea 93). Each
# pass is the same praxis.window_attention call on the same inputs as when run alone, so every
# output is bitwise the per-pass call's; "streams" runs pass 1 on a side stream so its kernels fill
# the SMs that pass 0's last wave leaves idle (and pass 0's leave for pass 1's).

@ops.op("praxis.window_attention_many")
def window_attention_many_ref(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                              layouts: list[WindowLayout]) -> list[Tensor]:
    """praxis.window_attention's reference per sequence: ``[window_attention(q_i, k_i, v_i, layout_i)]``."""
    return [window_attention_ref(q, k, v, lay) for q, k, v, lay in zip(qs, ks, vs, layouts)]


_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """One side stream per device, created once and kept for the process."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    side = _SIDE_STREAMS.get(idx)
    if side is None:
        side = _SIDE_STREAMS[idx] = torch.cuda.Stream(device=idx)
    return side


def streams_supported(qs: list[Tensor], layouts: list[WindowLayout]) -> bool:
    """Two CUDA sequences (the guided / unguided pair). Every served pair wins (stage 0, job 814:
    decoder 4372 and 8740, encoder 1288/1279 and 3472/3463). Metadata only, no host sync."""
    return len(qs) == 2 and all(q.is_cuda for q in qs) and qs[0].device == qs[1].device


@ops.implement("praxis.window_attention_many", "streams")
def window_attention_many_streams(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                                  layouts: list[WindowLayout]) -> list[Tensor]:
    """Pass 0 on the current stream, pass 1 on a side stream, each through the selected
    praxis.window_attention; fork (side waits on current) and join (current waits on side). The
    inputs stay referenced by the caller past the join; pass 1's output, allocated on the side
    stream, is record_stream'd on the current one. Anything else runs the passes in sequence."""
    if not streams_supported(qs, layouts):
        return [ops.call("praxis.window_attention", q, k, v, lay) for q, k, v, lay in zip(qs, ks, vs, layouts)]
    cur = torch.cuda.current_stream(qs[0].device)
    side = _side_stream(qs[0].device)
    side.wait_stream(cur)
    out0 = ops.call("praxis.window_attention", qs[0], ks[0], vs[0], layouts[0])
    with torch.cuda.stream(side):
        out1 = ops.call("praxis.window_attention", qs[1], ks[1], vs[1], layouts[1])
    cur.wait_stream(side)
    out1.record_stream(cur)
    return [out0, out1]


@ops.op("praxis.expert_attention")
def expert_attention_ref(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    """The action expert's attention: q [1, H, Q, D], k / v [1, H, KV, D], dense bool mask [Q, KV]."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])


@ops.implement("praxis.expert_attention", "triton")
def expert_attention_triton(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    """Split-KV Triton kernel (kernels/expert_attention.py) reading the bool mask
    directly: the same math in another order, fixed-order merge (bitwise reproducible). Returns a
    [1, H, Q, D] view of token-major storage. Unsupported inputs take the reference."""
    from ..kernels import expert_attention as kern
    if not kern.supported(q, k, v, mask):
        return expert_attention_ref(q, k, v, mask)
    return kern.expert_attention(q, k, v, mask)
