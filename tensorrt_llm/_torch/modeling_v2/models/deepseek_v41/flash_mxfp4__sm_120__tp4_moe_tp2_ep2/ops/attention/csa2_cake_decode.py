# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 sparse attention of a generation step on the Cake DeepSeek-V4.1 mixed-cache sparse-MLA decode
(``csrc/cakeSparseMlaDsv41Mixed*``, ``csrc/cake_sparse_mla_dsv41_mixed_*``; adapted from FlashInfer's Cake export).

The CSA2 pools are byte-identical to the DeepSeek-V4.1 ``fp8_dsv41_fp4_ca`` footer formats at page size 1:

* SWA rows ``[rows, 528]``: 512 E4M3 + 16 UE8M0 scales per 32 channels;
* main (compressed) rows ``[rows, 288]``: 256 B packed E2M1 (low nibble = even channel) + 32 E4M3 scales per 16.

So the decode reads both pools in place and dequantizes on chip (exact: E4M3 x 2^e and E2M1 x E4M3 are representable
in BF16), with BF16 QK / PV, fp32 softmax and accumulation, and the attention-sink epilogue (``out *= sigmoid(lse -
sink)``). Split partials are fp32, merged by one fp32 merge launch, one BF16 output rounding. No staging of the
selected rows into a BF16 bank (the FA2 path's ``gather_dequant_rows``), no host sync: CUDA-graph safe once a shape's
scratch exists (`csa2_cake_plan`, built by an eager step).

Two ops: `csa2_cake_main_slots` turns one layer group's index selections into the int32 main-pool rows the decode
takes (one launch per group of a step); `csa2_cake_decode` runs the decode (and its merge). The window's SWA rows
come from the step's `csa2_swa_slots` reads of every layer, converted to int32 once per step by the Target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
    csa2_unpack_rows,
)

from ... import native_ops
from ...kernels.attention import cake_plan as _cp
from ...kernels.attention.cake_slots import cake_main_slots

HEAD_DIM, SWA_ROW, MAIN_ROW, WINDOW = 512, 528, 288, 128
# Decode counts whose decode body fires its PDL trigger on entry, so the merge and the O-A behind it launch while the
# body runs. Launch timing only (every dependent waits for the whole body grid before it reads or writes global
# memory). On only at the counts with a measured same-slot win (cold-L2 40-layer chain).
_BODY_TRIGGER_ENTRY_ROWS = frozenset((1, 2, 3, 4))


@dataclass
class CakeScratch:
    """One decode shape's launch plan (`cake_plan.plan`) and its scratch: the base-2 LSE and the fp32 split partials,
    shared by every layer of a step (the calls run one after another on one stream; nothing outlives a call)."""

    plan: _cp.CakePlan
    rows: int
    swa_width: int
    main_width: int
    lse: torch.Tensor
    mid_out: torch.Tensor
    mid_lse: torch.Tensor


def csa2_cake_plan(rows: int, swa_width: int, main_width: int, device) -> CakeScratch:
    """The plan and scratch of `rows` 16-head queries over `swa_width` window rows and `main_width` (0: none)
    compressed rows each (a setup helper: host planning and allocation, eager)."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    plan = _cp.plan(rows, swa_width, main_width, _cp.num_sms(index))
    splits = plan.num_splits  # the partials are passed only when the call splits
    heads = _cp.HEADS
    f32 = dict(dtype=torch.float32, device=device)
    return CakeScratch(
        plan,
        rows,
        swa_width,
        main_width,
        torch.empty((rows, heads), **f32),
        torch.empty((rows, heads, splits, HEAD_DIM), **f32),
        torch.empty((rows, heads, splits), **f32),
    )


def _main_rows_ref(topk, table, rid, visible, rows_per_page, capacity):
    p = topk.long()
    blk = torch.div(p.clamp_min(0), rows_per_page, rounding_mode="floor")
    inside = (p >= 0) & (p < visible.long().unsqueeze(-1)) & (blk < table.shape[1])
    page = table.long()[rid.long().unsqueeze(-1).expand_as(p), blk.clamp(0, table.shape[1] - 1)]
    slot = page * rows_per_page + p.clamp_min(0) % rows_per_page
    return torch.where(inside & (page >= 0) & (slot < capacity), slot, -1).int()


class Csa2CakeMainSlots(OpWrapper):
    """int32 `[n, k]`: the selections `topk` int32 `[n, k]` (compressed positions, -1 none, contiguous) mapped through
    the KV owner's GLOBAL page table `table` (int32 `[requests, pages]`, `rows_per_page = 128 // ratio` rows a page)
    into flat rows of its packed main pool of `capacity` rows: `table[rid, p // rpp] * rpp + p % rpp`, -1 for a -1
    selection, at or past the query's `visible` compressed length, past the table, on an unmapped page or past the
    pool (stock's `_map_global_slots`, plus the Cake prep's pool bound)."""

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
        return cake_main_slots(topk, table, rid, visible, rows_per_page, capacity)

    def reference(
        self,
        topk: torch.Tensor,
        table: torch.Tensor,
        rid: torch.Tensor,
        visible: torch.Tensor,
        rows_per_page: int,
        capacity: int,
    ) -> torch.Tensor:
        """The mapping in plain torch."""
        return _main_rows_ref(topk, table, rid, visible, rows_per_page, capacity)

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
        assert table.shape[0] > int(rid.max()) if rid.numel() else True, (
            "every query's request has a table row"
        )


class Csa2CakeDecode(OpWrapper):
    """CSA2 sparse attention of a generation step: `out[i]` = sink attention of `q[i]` over its SWA rows and, on a
    compressed layer, its compressed rows.

    `q` bf16 `[n, 16, 512]` contiguous (RoPE applied), `sink` fp32 `[16]`, `swa_pool` the layer's packed SWA rows
    (uint8 `[rows, 528]`, 16-byte aligned rows) with `swa_slots` int32 `[n, 128]` (contiguous, flat rows, -1 none);
    on a compressed layer `main_pool` the owner's packed GLOBAL rows (`[rows, 288]`) with `main_slots` int32 `[n, k]`
    (`csa2_cake_main_slots`), else None. `plan` is `csa2_cake_plan(n, 128, k or 0, ...)`. `merge_trigger_first`: the
    next launch is a PDL kernel that reads the output only after its griddepcontrol.wait (`csa2_lowm_wo_a`), so the
    split merge may trigger its dependents first (launch timing only). Returns bf16 `[n, 16, 512]`.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode c1, a window-only layer (0, 1): main-only body", spec=dict(n=1, main=0)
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
    The kernel rounds the probabilities to bf16 for PV and accumulates in its own order with fp32 split partials;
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
        plan: CakeScratch,
        merge_trigger_first: bool = False,
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        split = plan.plan.num_splits > 1
        native_ops.cake_sparse_mla_dsv41_mixed_decode(
            q,
            swa_pool,
            swa_slots,
            main_pool,
            main_slots,
            sink,
            out,
            plan.lse,
            plan.mid_out if split else None,
            plan.mid_lse if split else None,
            plan.plan.decode_body,
            plan.plan.chunks_per_block,
            float(scale),
            bool(merge_trigger_first),
            q.shape[0] in _BODY_TRIGGER_ENTRY_ROWS,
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
        plan: CakeScratch,
        merge_trigger_first: bool = False,
    ) -> torch.Tensor:
        """fp32 softmax attention over the dequantized rows (`csa2_unpack_rows.reference`), the sink in the
        denominator (a zero value), in blocks of 128 queries; `plan` and `merge_trigger_first` are ignored."""
        n, heads, _ = q.shape
        out = torch.zeros(n, heads, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
        s32 = sink.float()
        for lo in range(0, n, 128):
            hi = min(lo + 128, n)
            r = swa_slots[lo:hi].long()
            kv = csa2_unpack_rows.reference(swa_pool[r.clamp_min(0)], "swa", torch.float32)
            valid = r >= 0
            if main_slots is not None:
                mr = main_slots[lo:hi].long()
                kv = torch.cat(
                    [
                        kv,
                        csa2_unpack_rows.reference(
                            main_pool[mr.clamp_min(0)], "main", torch.float32
                        ),
                    ],
                    1,
                )
                valid = torch.cat([valid, mr >= 0], 1)
            s = torch.einsum("nhd,nkd->nhk", q[lo:hi].float(), kv) * scale
            s = s.masked_fill(~valid[:, None, :], float("-inf"))
            mx = torch.maximum(s.amax(-1, keepdim=True), s32[None, :, None])
            p = (s - mx).exp()
            den = p.sum(-1, keepdim=True) + (s32[None, :, None] - mx).exp()
            out[lo:hi] = (torch.einsum("nhk,nkd->nhd", p, kv) / den).to(torch.bfloat16)
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_slots: Optional[torch.Tensor],
        scale: float,
        plan: CakeScratch,
        merge_trigger_first: bool = False,
    ) -> None:
        # The decode reads the rows the slots name without a bound check: a slot past its pool reads other memory.
        assert int(swa_slots.max()) < swa_pool.shape[0], (
            "every SWA slot is a row of the pool (or -1)"
        )
        if main_slots is not None:
            assert main_pool is not None and int(main_slots.max()) < main_pool.shape[0], (
                "every compressed slot is a row of the main pool (or -1)"
            )
        else:
            assert main_pool is None, "main rows without slots are silently ignored"
        assert (plan.rows, plan.swa_width, plan.main_width) == (
            q.shape[0],
            swa_slots.shape[1],
            0 if main_slots is None else main_slots.shape[1],
        ), "the plan's geometry is the call's (the body and its splits follow it)"


csa2_cake_main_slots = Csa2CakeMainSlots()
csa2_cake_decode = Csa2CakeDecode()
