# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 sparse attention of a generation step on the DeepSeek-V4.1 mixed-cache sparse-MLA decode
(``csrc/sparseMlaMixed*``, ``csrc/sparse_mla_mixed_*``; adapted from FlashInfer's SM120 sparse-MLA export).

The CSA2 pools are byte-identical to the DeepSeek-V4.1 ``fp8_dsv41_fp4_ca`` footer formats at page size 1:

* SWA rows ``[rows, 528]``: 512 E4M3 + 16 UE8M0 scales per 32 channels;
* main (compressed) rows ``[rows, 288]``: 256 B packed E2M1 (low nibble = even channel) + 32 E4M3 scales per 16.

So the decode reads both pools in place and dequantizes on chip (exact: E4M3 x 2^e and E2M1 x E4M3 are representable
in BF16), with BF16 QK / PV, fp32 softmax and accumulation, and the attention-sink epilogue (``out *= sigmoid(lse -
sink)``). A split call writes fp32 partials, merged by one fp32 merge launch, one BF16 output rounding. No staging of
the selected rows into a BF16 bank, no host sync: CUDA-graph safe once the call's shape has run eagerly (the op makes
its launch plan and scratch on a shape's first call).

Two ops: `csa2_main_slots` turns one layer group's index selections into the int32 main-pool rows the decode
takes (one launch per group of a step); `csa2_mixed_decode` runs the decode (and its merge). The window's SWA rows
come from the step's `csa2_swa_slots` reads of every layer, converted to int32 once per step by the Target.

Naming: in these ops "main" (`main_pool`, `main_slots`, `main_width`) is the compressed rows, the KV owner's GLOBAL
pool. FlashInfer's planner and the native op call the SWA cache the main cache and the compressed cache the extra one
(`mixed_plan` documents the mapping).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops
from ...kernels.attention import mixed_plan as _cp
from ...kernels.attention.mixed_slots import mixed_main_slots
from .csa2_fa2_attention import HEAD_DIM, main_pool_rows, sink_attention_reference

# Decode counts whose decode body fires its PDL trigger on entry, so the merge and the O-A behind it launch while the
# body runs. Launch timing only (every dependent waits for the whole body grid before it reads or writes global
# memory). On only at the counts with a measured same-slot win (cold-L2 40-layer chain).
_BODY_TRIGGER_ENTRY_ROWS = frozenset((1, 2, 3, 4))


@dataclass
class _MixedScratch:
    """The scratch of one bucket of decode row counts: the base-2 LSE and, when a count of the bucket splits, the fp32
    split partials with room for the bucket's largest split count (the native op takes partials of at least the
    call's splits)."""

    lse: torch.Tensor
    mid_out: Optional[torch.Tensor]
    mid_lse: Optional[torch.Tensor]


# The decode's scratch, one set per GPU, window and compressed width and bucket of row counts (the powers of two: a
# call of `n` rows uses the first `n` rows of its bucket's set), made on the bucket's first call and kept here: a
# CUDA graph replays the addresses its capture saw, and the engine runs every decode batch size eagerly before it
# captures graphs, so the set exists before any capture reads it. Eager batch sizes of up to 4096 rows (the paged
# path's cap) share 13 sets per width pair instead of one set per size. Every layer of a step shares its set (the
# calls run one after another on one stream). A set is never freed: the split merge still reads the partials after
# the op returns (it runs under PDL), so memory freed at the return could be handed to a later kernel and overwritten
# while it is being read.
_SCRATCH: dict = {}
_PLANS: dict = {}


def _plan(index: int, rows: int, swa_width: int, main_width: int) -> _cp.MixedPlan:
    key = (index, rows, swa_width, main_width)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _cp.plan(rows, swa_width, main_width, _cp.num_sms(index))
    return plan


def _scratch(
    device: torch.device, rows: int, swa_width: int, main_width: int
) -> tuple[_cp.MixedPlan, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """`(plan, lse, mid_out, mid_lse)` of a call of `rows` rows: views of the first `rows` rows of its bucket's set."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    bucket = 1 << (rows - 1).bit_length()
    key = (index, bucket, swa_width, main_width)
    scratch = _SCRATCH.get(key)
    if scratch is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "the mixed decode makes a bucket's scratch on its first (eager) call, before any CUDA graph capture"
        )
        splits = max(
            _plan(index, r, swa_width, main_width).num_splits
            for r in range(bucket // 2 + 1, bucket + 1)
        )
        f32 = dict(dtype=torch.float32, device=device)
        split = splits > 1
        scratch = _SCRATCH[key] = _MixedScratch(
            torch.empty((bucket, _cp.HEADS), **f32),
            torch.empty((bucket, _cp.HEADS, splits, HEAD_DIM), **f32) if split else None,
            torch.empty((bucket, _cp.HEADS, splits), **f32) if split else None,
        )
    plan = _plan(index, rows, swa_width, main_width)
    if plan.num_splits == 1:
        return plan, scratch.lse[:rows], None, None
    return plan, scratch.lse[:rows], scratch.mid_out[:rows], scratch.mid_lse[:rows]


class Csa2MainSlots(OpWrapper):
    """int32 `[n, k]`: the selections `topk` int32 `[n, k]` (compressed positions, -1 none, contiguous) mapped through
    the KV owner's GLOBAL page table `table` (int32 `[requests, pages]`, `rows_per_page = 128 // ratio` rows a page)
    of each query's request `rid [n]` (`0 <= rid < requests`; any stride, as `visible [n]`)
    into flat rows of its packed compressed ("main") pool of `capacity` rows: `table[rid, p // rpp] * rpp + p % rpp`,
    -1 for a -1 selection, at or past the query's `visible` compressed length, past the table, on an unmapped page or
    past the pool (stock's `_map_global_slots`, plus the pool bound)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode, ratio 2 (layers 2-19): eight requests of 2000-30000 history, 512 selections",
            spec=dict(hist=tuple(2000 + 4000 * i for i in range(8)), ratio=2),
        ),
        Cell(
            why="tp4 decode c1, ratio 1 (layers 20-39): one request at 34k context",
            spec=dict(hist=(34000,), ratio=1),
        ),
        Cell(
            why="tp4 decode at the largest graph size: 128 requests, ratio 1",
            spec=dict(hist=tuple(100 + 260 * i for i in range(128)), ratio=1),
        ),
        Cell(
            why="ratio 1: fewer visible positions than selections, an unmapped page, a page past the pool",
            spec=dict(hist=(300, 40, 700), ratio=1, hole=True),
        ),
    )
    note = "Integer mapping: bit for bit the reference."

    def __call__(
        self,
        topk: torch.Tensor,
        table: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        rows_per_page: int,
        capacity: int,
    ) -> torch.Tensor:
        return mixed_main_slots(topk, table, rid, visible, rows_per_page, capacity)

    def reference(
        self,
        topk: torch.Tensor,
        table: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        rows_per_page: int,
        capacity: int,
    ) -> torch.Tensor:
        """The page-table mapping of the FA2 context op (`main_pool_rows`) with the pool bound."""
        rows = main_pool_rows(topk, table, rid, visible, rows_per_page)
        return torch.where(rows < capacity, rows, -1).int()

    def is_valid(
        self,
        topk: torch.Tensor,
        table: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        rows_per_page: int,
        capacity: int,
    ) -> None:
        assert topk.dim() == 2 and topk.stride(1) == 1, "topk rows with unit column stride"
        assert table.dim() == 2 and table.stride(1) == 1, (
            "the page table's rows with unit column stride"
        )
        assert rid.shape == visible.shape == (topk.shape[0],)
        if rid.numel():
            assert 0 <= int(rid.min()) and int(rid.max()) < table.shape[0], (
                "every query's request is a row of the table (a negative id would index another row)"
            )


class Csa2MixedDecode(OpWrapper):
    """CSA2 sparse attention of a generation step: `out[i]` = sink attention of `q[i]` over its SWA rows and, on a
    compressed layer, its compressed rows.

    `q` bf16 `[n, 16, 512]` contiguous (RoPE applied), `sink` fp32 `[16]`, `swa_pool` the layer's packed SWA rows
    (uint8 `[rows, 528]`, 16-byte aligned rows) with `swa_slots` int32 `[n, w]` (contiguous, flat rows, -1 none);
    on a compressed layer `main_pool` the owner's packed GLOBAL rows (`[rows, 288]`) with `main_slots` int32 `[n, k]`
    (`csa2_main_slots`), else None. The op picks the decode body and the split count from `(n, w, k)`
    (`mixed_plan.plan`). `merge_trigger_first`: the caller's next launch is a PDL kernel that reads the output only
    after its griddepcontrol.wait (`csa2_lowm_wo_a`), so the split merge may trigger its dependents first (launch
    timing only). Returns bf16 `[n, 16, 512]`.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode c1, a window-only layer (0, 1): the SWA-only body",
            spec=dict(n=1, main=0),
        ),
        Cell(
            why="tp4 decode c1, a compressed layer: 512 selections (fold body, 10 splits)",
            spec=dict(n=1, main=512),
        ),
        Cell(
            why="tp4 decode, 4 rows (the body's entry trigger), compressed layer",
            spec=dict(n=4, main=512),
        ),
        Cell(why="tp4 decode, 16 rows: the fold body's largest count", spec=dict(n=16, main=512)),
        Cell(why="tp4 decode, 64 rows: dual default body, split", spec=dict(n=64, main=512)),
        Cell(why="tp4 decode, 128 rows, compressed layer: one split", spec=dict(n=128, main=512)),
        Cell(why="tp4 decode, 32 rows, window-only layer", spec=dict(n=32, main=0)),
        Cell(
            why="masked slots: -1 rows in the window and selections, a query with none",
            spec=dict(n=8, main=512, holes=True),
        ),
    )
    note = """
    The kernel rounds the probabilities to bf16 for PV and accumulates in its own order (with fp32 split partials
    when the call splits);
    the dequantized rows are exact in bf16, so the agreement with the fp32 reference is bf16-level (the test states
    the band). A query that reads no row returns zero (the sink's value).
    """

    def __call__(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_slots: Optional[torch.Tensor],
        scale: float,
        merge_trigger_first: bool = False,
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        n = q.shape[0]
        if n == 0:
            return out
        main_width = 0 if main_slots is None else main_slots.shape[1]
        plan, lse, mid_out, mid_lse = _scratch(q.device, n, swa_slots.shape[1], main_width)
        native_ops.sparse_mla_mixed_decode(
            q,
            swa_pool,
            swa_slots,
            main_pool,
            main_slots,
            sink,
            out,
            lse,
            mid_out,
            mid_lse,
            plan.decode_body,
            plan.chunks_per_block,
            float(scale),
            bool(merge_trigger_first),
            n in _BODY_TRIGGER_ENTRY_ROWS,
        )
        return out

    def reference(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_slots: Optional[torch.Tensor],
        scale: float,
        merge_trigger_first: bool = False,
    ) -> torch.Tensor:
        """The FA2 context op's fp32 sink attention over the dequantized rows (`sink_attention_reference`);
        `merge_trigger_first` is ignored."""
        return sink_attention_reference(q, sink, swa_pool, swa_slots, main_pool, main_slots, scale)

    def is_valid(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_slots: Optional[torch.Tensor],
        scale: float,
        merge_trigger_first: bool = False,
    ) -> None:
        # The decode reads the rows the slots name without a bound check: a slot past its pool reads other memory.
        if swa_slots.numel():
            assert int(swa_slots.max()) < swa_pool.shape[0], (
                "every SWA slot is a row of the pool (or -1)"
            )
        if main_slots is not None and main_slots.numel():
            assert main_pool is not None and int(main_slots.max()) < main_pool.shape[0], (
                "every compressed slot is a row of the main pool (or -1)"
            )


csa2_main_slots = Csa2MainSlots()
csa2_mixed_decode = Csa2MixedDecode()
