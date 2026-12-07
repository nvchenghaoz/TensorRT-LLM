# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 sparse attention of a context tile of at least `MIN_ROWS` rows on FlashInfer's SM120 DeepSeek-V4.1 sparse-MLA
direct prefill (`flashinfer.mla.SparseMLASm120Wrapper`, `backend="sparse"`, `compute_precision="bf16"`).

The wrapper reads CSA2's packed pools in place at page size 1 (the `[rows, 528]` SWA rows and, on a compressed layer,
the owner's `[rows, 288]` main rows are byte-identical to its DeepSeek-V4.1 `ue8m0_g32` FP8 cache and V41_FP4 extra
cache), dequantizes exactly to BF16 on chip and runs BF16 QK / PV with FP32 accumulation and softmax, then the same
sink correction as the FA2 path (`out *= sigmoid(lse - sink)`); a query without a row is exactly zero. Every query
reads its own rows by int32 flat slot (-1 masks a slot): the window's from the step's SWA slots, the selections'
through `csa2_cake_main_slots`, as the Cake decode takes them. No staging of a BF16 bank of the step's distinct rows
and no host sync (the FA2 path's `torch.unique` and `gather_dequant_rows`).

FlashInfer runs this route as a prefill from 65 query rows (below it decodes, with split scratch), so the context
tiles of 1..64 rows keep `csa2_fa2_context`. The old SM120 stack served its shared-context prefill tiles the same way
(`attention/backends/sparse/csa2/fi_sparse_prefill.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .csa2_cake_decode import csa2_cake_decode

HEAD_DIM, SWA_ROW, MAIN_ROW, WINDOW = 512, 528, 288, 128
MIN_ROWS = 65  # FlashInfer's Full-BF16 route prefills from here (at 64 rows and below it decodes)


@dataclass
class Csa2FiPrefillPlan:
    """A FlashInfer sparse-MLA wrapper for one context geometry: `rows` queries of `heads` heads over `swa_width` window
    slots and `main_width` (0: none) compressed slots each; `lse` its base-2 LSE output."""

    wrapper: Any
    rows: int
    heads: int
    swa_width: int
    main_width: int
    lse: torch.Tensor


def csa2_fi_prefill_plan(
    rows: int, heads: int, swa_width: int, main_width: int, device
) -> Csa2FiPrefillPlan:
    """The wrapper of one context geometry (a setup helper, eager): the dual-cache form (`extra_kv_fp4`) on a
    compressed layer. The caller keeps it per geometry (the wrapper memoizes its prepared launch per call shape)."""
    from flashinfer.mla import SparseMLASm120Wrapper

    device = torch.device(device)
    wrapper = SparseMLASm120Wrapper(
        kv_cache_format="fp8",
        kv_scale_format="ue8m0_g32",
        extra_kv_fp4=main_width > 0,
        compute_precision="bf16",
        device=device,
        backend="sparse",
    )
    lse = torch.empty((rows, heads), dtype=torch.float32, device=device)
    return Csa2FiPrefillPlan(wrapper, rows, heads, swa_width, main_width, lse)


class Csa2FiSparsePrefill(OpWrapper):
    """CSA2 sparse attention of a context tile of `MIN_ROWS` rows or more: `out[i]` = sink attention of `q[i]` over its
    SWA rows and, on a compressed layer, its compressed rows.

    `q` bf16 `[n, h, 512]` contiguous (RoPE applied), `sink` fp32 `[h]`, `swa_pool` the layer's packed SWA rows (uint8
    `[rows, 528]`) with `swa_slots` int32 `[n, 128]` (flat rows, -1 none); on a compressed layer `main_pool` the
    owner's packed GLOBAL rows (`[rows, 288]`) with `main_slots` int32 `[n, k]` (`csa2_cake_main_slots`), else None.
    `plan` is `csa2_fi_prefill_plan(n, h, 128, k or 0, ...)`. Returns bf16 `[n, h, 512]`.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 context (16 heads), window-only layer: a 700-row prompt from scratch",
            spec=dict(reqs=((0, 700),), ratio=0),
        ),
        Cell(
            why="tp4 context, ratio 2: two requests, 300 history + 520 rows and a fresh 200",
            spec=dict(reqs=((300, 520), (0, 200)), ratio=2),
        ),
        Cell(
            why="tp4 context, ratio 1: a 2048-row chunk after 32k positions (the ~34k-token prompt's last chunk)",
            spec=dict(reqs=((32000, 2048),), ratio=1),
        ),
        Cell(
            why="tp4 context, ratio 1: bounded-replay floors (-1 window rows), an unmapped page, a row reading nothing "
            "(65 rows: the route's first prefill count)",
            spec=dict(reqs=((900, 45), (0, 20)), ratio=1, hole=True, empty=True),
        ),
    )
    note = """
    FlashInfer rounds the probabilities to bf16 for PV and accumulates in its own order; the dequantized rows are exact
    in bf16, so the agreement with the fp32 reference is bf16-level (the FA2 path's and the Cake decode's band).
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
        plan: Csa2FiPrefillPlan,
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        dual = main_slots is not None
        plan.wrapper.run(
            q,
            swa_pool.view(-1, 1, SWA_ROW),
            swa_slots,
            out,
            float(scale),
            attn_sink=sink,
            extra_kv_cache=main_pool.view(-1, 1, MAIN_ROW) if dual else None,
            extra_indices=main_slots,
            out_lse=plan.lse,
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
        plan: Csa2FiPrefillPlan,
    ) -> torch.Tensor:
        """`csa2_cake_decode.reference` (the same computation over the same slots): fp32 softmax attention over the
        dequantized rows, the sink in the denominator; `plan` is ignored."""
        return csa2_cake_decode.reference(
            q, sink, swa_pool.view(-1, SWA_ROW), swa_slots,
            None if main_pool is None else main_pool.view(-1, MAIN_ROW), main_slots, scale, None,
        )  # fmt: skip

    def is_valid(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_slots: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_slots: Optional[torch.Tensor],
        scale: float,
        plan: Csa2FiPrefillPlan,
    ) -> None:
        n, heads, dim = q.shape
        assert q.dtype == torch.bfloat16 and dim == HEAD_DIM and q.is_contiguous(), (
            "q is bf16 [n, h, 512]"
        )
        assert n >= MIN_ROWS, (
            "below 65 rows FlashInfer's route decodes: context tiles that small take FA2"
        )
        assert sink.dtype == torch.float32 and sink.shape == (heads,), "one fp32 sink per head"
        assert (
            swa_pool.dtype == torch.uint8
            and swa_pool.shape[-1] == SWA_ROW
            and swa_pool.is_contiguous()
        )
        assert swa_slots.dtype == torch.int32 and swa_slots.shape == (n, WINDOW)
        # The kernel reads the rows the slots name without a bound check: a slot past its pool reads other memory.
        assert int(swa_slots.max()) < swa_pool.numel() // SWA_ROW, (
            "every SWA slot is a row of the pool (or -1)"
        )
        if main_slots is None:
            assert main_pool is None, "main rows without slots are silently ignored"
        else:
            assert (
                main_pool is not None
                and main_pool.dtype == torch.uint8
                and main_pool.shape[-1] == MAIN_ROW
            )
            assert (
                main_pool.is_contiguous()
                and main_slots.dtype == torch.int32
                and main_slots.shape[0] == n
            )
            assert int(main_slots.max()) < main_pool.numel() // MAIN_ROW, (
                "every compressed slot is a row of the main pool (or -1)"
            )
        assert (plan.rows, plan.heads, plan.swa_width, plan.main_width) == (
            n,
            heads,
            WINDOW,
            0 if main_slots is None else main_slots.shape[1],
        ), "the plan's geometry is the call's"


csa2_fi_sparse_prefill = Csa2FiSparsePrefill()
