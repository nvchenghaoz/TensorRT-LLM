# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 shared-context prefill on FlashInfer's SM120 DeepSeek-V4.1 FullBF16 direct sparse prefill.

``CSA2FlashInfer``'s shared-context route stages a BF16 bank (``stage_shared_rows``:
SharedCompact plus the bank decode), then runs FA2 paged prefill over one-row pages and a
sink correction (``CSA2FlashInfer.run_shared``). FlashInfer's SM120 sparse-MLA
``backend="sparse", compute_precision="bf16"`` direct prefill reads CSA2's packed
``[rows, 528]`` SWA and ``[rows, 288]`` main pools in place (page_size=1 views are
byte-identical to the DeepSeek-V4.1 row layouts), dequantizes exactly to BF16 on chip, and
runs BF16 QK / PV with FP32 accumulation and softmax plus the same sink correction
``out *= sigmoid(lse - sink)``. Empty rows are exactly zero.

This module adds one Triton launch that turns a shared-plan query's selections into the
int32 physical slots FlashInfer takes (``-1`` masks a slot), with the validity rules of
``SharedCompactKernel`` and the pool rows the bank decode reads for them, so the attention
sees the same rows (in selection order, with holes masked instead of compacted): the same
math in another order.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

_HEAD_DIM = 512
_SWA_ROW_BYTES = 528
_MAIN_ROW_BYTES = 288
# Below this many query rows FlashInfer's FullBF16 route decodes rather than prefills.
MIN_QUERY_ROWS = 65

_RUNTIME_INTS = [
    "swa_rs",
    "swa_cs",
    "swa_capacity",
    "swa_pages_cols",
    "swa_pages_stride",
    "swa_page_size",
    "window",
    "main_rs",
    "main_cs",
    "main_capacity",
    "table_rows",
    "table_cols",
    "table_stride",
    "page_size",
    "max_positions",
    "main_pages_rows",
    "main_pages_cols",
    "main_pages_stride",
    "main_page_size",
    "request_count",
]


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _shared_prefill_index_kernel(
    swa_ptr,
    swa_rs,
    swa_cs,
    swa_capacity,
    positions_ptr,
    requests_ptr,
    first_ptr,
    floors_ptr,
    swa_offsets_ptr,
    main_offsets_ptr,
    swa_pages_ptr,
    swa_pages_cols,
    swa_pages_stride,
    swa_page_size,
    window,
    swa_out,
    main_ptr,
    main_rs,
    main_cs,
    main_capacity,
    table_ptr,
    table_rows,
    table_cols,
    table_stride,
    page_size,
    max_positions,
    visible_ptr,
    main_pages_ptr,
    main_pages_rows,
    main_pages_cols,
    main_pages_stride,
    main_page_size,
    main_out,
    request_count,
    SWA_W: tl.constexpr,
    SWA_P2: tl.constexpr,
    MAIN_W: tl.constexpr,
    MAIN_P2: tl.constexpr,
    HAS_MAIN: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    request = tl.load(requests_ptr + q).to(tl.int64)
    request_valid = (request >= 0) & (request < request_count)
    safe_request = tl.minimum(tl.maximum(request, 0), request_count - 1)
    position = tl.load(positions_ptr + q).to(tl.int64)
    # SharedCompactKernel: a request's first SWA bank row is position
    # max(positions[first[r]] - window + 1, 0, floors[r]).
    first = tl.load(first_ptr + safe_request).to(tl.int64)
    swa_start = tl.load(positions_ptr + first).to(tl.int64) - window + 1
    swa_start = tl.maximum(swa_start, 0)
    swa_start = tl.maximum(swa_start, tl.load(floors_ptr + safe_request).to(tl.int64))
    swa_begin = tl.load(swa_offsets_ptr + safe_request).to(tl.int64)
    swa_end = tl.load(swa_offsets_ptr + safe_request + 1).to(tl.int64)
    # A SWA column is kept when its slot is a pool row and its bank row lies inside the
    # request's SWA bank domain.
    cols = tl.arange(0, SWA_P2)
    live = cols < SWA_W
    slot = tl.load(swa_ptr + q * swa_rs + cols * swa_cs, mask=live, other=-1).to(tl.int64)
    logical = position - SWA_W + 1 + cols
    row = swa_begin + logical - swa_start
    valid = (slot >= 0) & (slot < swa_capacity) & (row >= swa_begin) & (row < swa_end)
    valid = valid & request_valid & live
    # The bank decode reads bank row ``row`` from logical ``row - begin + start`` of the
    # request's SWA page table, i.e. ``logical``.
    column = logical // swa_page_size
    valid = valid & (logical >= 0) & (column < swa_pages_cols)
    page = tl.load(
        swa_pages_ptr + safe_request * swa_pages_stride + column, mask=valid, other=-1
    ).to(tl.int64)
    physical = page * swa_page_size + logical % swa_page_size
    valid = valid & (page >= 0) & (physical < swa_capacity)
    tl.store(swa_out + q * SWA_W + cols, tl.where(valid, physical, -1).to(tl.int32), mask=live)
    if HAS_MAIN:
        main_begin = tl.load(main_offsets_ptr + safe_request).to(tl.int64)
        main_end = tl.load(main_offsets_ptr + safe_request + 1).to(tl.int64)
        visible = tl.load(visible_ptr + q).to(tl.int64)
        mcols = tl.arange(0, MAIN_P2)
        mlive = mcols < MAIN_W
        x = tl.load(main_ptr + q * main_rs + mcols * main_cs, mask=mlive, other=-1).to(tl.int64)
        # ``map_logical_slot`` with the plan's query request, visibility applied.
        lx = tl.maximum(x, 0)
        mpage = lx // page_size
        has_table = (table_rows > 0) & (table_cols > 0)
        table_request = tl.minimum(tl.maximum(request, 0), table_rows - 1)
        safe_page = tl.minimum(mpage, table_cols - 1)
        mphys = tl.load(
            table_ptr + table_request * table_stride + safe_page,
            mask=mlive & has_table & (x >= 0),
            other=-1,
        ).to(tl.int64)
        ok = has_table & (x >= 0) & (x < max_positions) & (mpage < table_cols)
        ok = ok & (request >= 0) & (request < table_rows) & (mphys >= 0) & (x < visible)
        mslot = tl.where(ok, mphys * page_size + lx % page_size, -1)
        ok = (mslot >= 0) & (mslot < main_capacity) & (x >= 0) & (x < main_end - main_begin)
        ok = ok & request_valid & mlive
        # The bank decode reads main bank row ``begin + x`` from the request's main page
        # table, the same page table the mapping resolves through.
        dcol = lx // main_page_size
        ok = ok & (dcol < main_pages_cols) & (safe_request < main_pages_rows)
        dpage = tl.load(
            main_pages_ptr + safe_request * main_pages_stride + dcol, mask=ok, other=-1
        ).to(tl.int64)
        dslot = dpage * main_page_size + lx % main_page_size
        ok = ok & (dpage >= 0) & (dslot < main_capacity)
        tl.store(
            main_out + q * MAIN_W + mcols, tl.where(ok, dslot, -1).to(tl.int32), mask=mlive
        )


def _row_stride(table: torch.Tensor) -> int:
    return int(table.stride(0)) if table.shape[0] > 1 else int(table.shape[1])


def prepare_shared_prefill_indices(
    swa_pool, swa_slots, main_pool, main_logical, mapping, plan, swa_out, main_out=None
):
    """Write int32 physical SWA / main slots (``-1`` = masked) for one shared-plan tile."""
    count, swa_width = swa_slots.shape
    has_main = main_logical is not None and main_logical.shape[1] > 0
    if has_main:
        table, page_size, max_positions, _, visible = mapping
        table_rows, table_cols = table.shape
        main_width = int(main_logical.shape[1])
        main_pages = plan.main_pages if plan.main_pages is not None else table
        main_page_size = plan.main_page_size if plan.main_pages is not None else page_size
    else:
        table, page_size, max_positions, visible = swa_out, 1, 0, plan.query_positions
        table_rows, table_cols = 0, 0
        main_width = 1
        main_pages, main_page_size = plan.swa_pages, 1
    swa_pages = plan.swa_pages
    _shared_prefill_index_kernel[(count,)](
        swa_slots,
        swa_slots.stride(0),
        swa_slots.stride(1) if swa_width > 1 else 1,
        int(swa_pool.shape[0]),
        plan.query_positions,
        plan.query_requests,
        plan.swa_first,
        plan.swa_floors,
        plan.swa_offsets,
        plan.main_offsets,
        swa_pages,
        int(swa_pages.shape[1]),
        _row_stride(swa_pages),
        int(plan.swa_page_size),
        int(plan.window),
        swa_out,
        main_logical if has_main else swa_slots,
        main_logical.stride(0) if has_main else 0,
        (main_logical.stride(1) if main_width > 1 else 1) if has_main else 1,
        int(main_pool.shape[0]) if has_main else 0,
        table,
        int(table_rows),
        int(table_cols),
        _row_stride(table) if has_main else 0,
        int(page_size),
        int(max_positions),
        visible,
        main_pages,
        int(main_pages.shape[0]),
        int(main_pages.shape[1]),
        _row_stride(main_pages),
        int(main_page_size),
        main_out if has_main else swa_out,
        int(plan.num_requests),
        SWA_W=int(swa_width),
        SWA_P2=triton.next_power_of_2(max(int(swa_width), 1)),
        MAIN_W=main_width,
        MAIN_P2=triton.next_power_of_2(main_width),
        HAS_MAIN=has_main,
        num_warps=4,
    )


@functools.lru_cache(maxsize=None)
def fi_prefill_available(device_index: int) -> bool:
    """Whether FlashInfer's SM120 DeepSeek-V4.1 FullBF16 sparse prefill can serve this device."""
    if torch.cuda.get_device_capability(device_index)[0] != 12:
        return False
    try:
        from flashinfer.mla import SparseMLASm120Wrapper  # noqa: F401
    except Exception:  # noqa: BLE001 - a FlashInfer without the route
        return False
    return True


def _pool_ok(pool, row_bytes) -> bool:
    return (
        pool is not None
        and pool.is_cuda
        and pool.dtype == torch.uint8
        and pool.ndim == 2
        and pool.shape[1] == row_bytes
        and pool.stride(1) == 1
        and pool.stride(0) == row_bytes
        and pool.data_ptr() % 16 == 0
        and 0 < pool.shape[0] < 2**31
    )


def _pages_ok(pages) -> bool:
    return (
        pages.dtype == torch.int32
        and pages.ndim == 2
        and (pages.shape[1] <= 1 or pages.stride(1) == 1)
    )


def supported(q, swa_pool, swa_slots, main_pool, main_logical, mapping, plan) -> bool:
    """Whether the direct prefill serves this shared-plan tile (else the staged path does)."""
    count, heads, dim = q.shape
    if not q.is_cuda or not fi_prefill_available(q.device.index):
        return False
    if dim != _HEAD_DIM or q.dtype != torch.bfloat16 or not q.is_contiguous():
        return False
    if count < MIN_QUERY_ROWS or heads > 128 or plan is None:
        return False
    if not _pool_ok(swa_pool, _SWA_ROW_BYTES) or swa_slots is None or swa_slots.ndim != 2:
        return False
    if swa_slots.shape != (count, 128) or swa_slots.dtype not in (torch.int32, torch.int64):
        return False
    if not _pages_ok(plan.swa_pages):
        return False
    if main_logical is not None and main_logical.shape[1] > 0:
        # Premapped main slots (no mapping) keep the staged path.
        if mapping is None or not _pool_ok(main_pool, _MAIN_ROW_BYTES):
            return False
        if main_logical.ndim != 2 or main_logical.shape[0] != count:
            return False
        if main_logical.dtype not in (torch.int32, torch.int64):
            return False
        table, page_size = mapping[0], mapping[1]
        if not _pages_ok(table) or int(page_size) <= 0:
            return False
        if mapping[4].numel() != count:
            return False
        if plan.main_pages is not None and not _pages_ok(plan.main_pages):
            return False
    return True


class FISharedPrefill:
    """Per-shape int32 index scratch, one FullBF16 wrapper per cache form, and the launch."""

    _MAX_SHAPES = 8
    # One LRU of index / LSE scratch per shape for every layer: layers run one after another
    # on one stream and the scratch never outlives a call (``out`` is returned), while
    # per-layer copies would multiply it by the layer count.
    _SHARED_BUFFERS: dict[tuple, dict[str, torch.Tensor]] = {}

    def __init__(self) -> None:
        self._buffers = FISharedPrefill._SHARED_BUFFERS
        self._wrappers: dict[tuple, object] = {}
        self._views: dict[str, tuple] = {}

    def _view(self, name, pool, row_bytes):
        # The page_size=1 cache view of a persistent pool, reused while the pool is.
        cached = self._views.get(name)
        if cached is not None and cached[0] is pool:
            return cached[1]
        view = pool.view(pool.shape[0], 1, row_bytes)
        self._views[name] = (pool, view)
        return view

    def _wrapper(self, dual: bool, device):
        key = (dual, device)
        wrapper = self._wrappers.get(key)
        if wrapper is None:
            from flashinfer.mla import SparseMLASm120Wrapper

            wrapper = SparseMLASm120Wrapper(
                kv_cache_format="fp8",
                kv_scale_format="ue8m0_g32",
                extra_kv_fp4=dual,
                compute_precision="bf16",
                device=device,
                backend="sparse",
            )
            self._wrappers[key] = wrapper
        return wrapper

    def _scratch(self, count, heads, swa_width, main_width, device):
        key = (count, heads, swa_width, main_width, device)
        # Pop and re-insert: the dict's order is the LRU order.
        buffers = self._buffers.pop(key, None)
        if buffers is None:
            # Eager prefill shapes vary per step; retain the most recent few only.
            while len(self._buffers) >= self._MAX_SHAPES:
                del self._buffers[next(iter(self._buffers))]
            buffers = {
                "swa": torch.empty((count, swa_width), dtype=torch.int32, device=device),
                "main": torch.empty((count, max(main_width, 1)), dtype=torch.int32, device=device),
                "lse": torch.empty((count, heads), dtype=torch.float32, device=device),
            }
        self._buffers[key] = buffers
        return buffers

    def __call__(
        self, q, swa_pool, swa_slots, main_pool, main_logical, mapping, plan, sink, scale, out
    ):
        count, heads, _ = q.shape
        swa_width = int(swa_slots.shape[1])
        has_main = main_logical is not None and main_logical.shape[1] > 0
        main_width = int(main_logical.shape[1]) if has_main else 0
        buffers = self._scratch(count, heads, swa_width, main_width, q.device)
        prepare_shared_prefill_indices(
            swa_pool,
            swa_slots,
            main_pool if has_main else None,
            main_logical if has_main else None,
            mapping,
            plan,
            buffers["swa"],
            buffers["main"] if has_main else None,
        )
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            sink = sink.float().contiguous()
        cache = self._view("swa", swa_pool, _SWA_ROW_BYTES)
        extra = self._view("main", main_pool, _MAIN_ROW_BYTES) if has_main else None
        self._wrapper(has_main, q.device).run(
            q,
            cache,
            buffers["swa"],
            out,
            scale,
            attn_sink=sink,
            extra_kv_cache=extra,
            extra_indices=buffers["main"] if has_main else None,
            out_lse=buffers["lse"],
        )
        return out
