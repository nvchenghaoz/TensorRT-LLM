# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context tile's attention inputs for the SM120 context attention tests (`csa2_fa2_context`,
`csa2_fi_sparse_prefill`); not a test module."""

import torch

__extra_import_path__ = ["../../.."]  # _v41_util
from _v41_util import DEV, gen_for  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
)

H, D, WIN, TOPK = 16, 512, 128, 512  # 64 heads over TP4; window 128; index top-k 512
SCALE = D**-0.5


def _step(cell):
    """The FA2 op's arguments (without the plan) for the cell's requests `(history, rows)`: the packed SWA rows of each
    request's last window and step rows (shuffled pool rows), the owner's packed main pool and page table (shuffled
    pages; `hole` unmaps one page and floors one request's window as a bounded replay does), each query's window rows
    and random selections of its visible compressed positions (-1 padded). `empty`: the last query reads nothing."""
    s, gen = cell.spec, gen_for(cell)
    reqs, ratio = list(s["reqs"]), s["ratio"]
    hole, empty = s.get("hole", False), s.get("empty", False)
    nreq = len(reqs)
    pos = torch.cat([torch.arange(h, h + n) for h, n in reqs]).to(DEV)
    rid = torch.cat([torch.full((n,), r) for r, (h, n) in enumerate(reqs)]).to(DEV)
    n = pos.shape[0]
    # SWA: positions max(0, h - 127) .. h + n - 1 of every request, at shuffled flat rows
    spans = [(max(0, h - WIN + 1), h + n) for h, n in reqs]
    total = sum(b - a for a, b in spans)
    flat = torch.randperm(total + 7, generator=gen, device=DEV)[:total]
    swa_pool = csa2_pack_rows(torch.randn(total + 7, D, generator=gen, device=DEV), "swa")
    base, off = [], 0
    for a, b in spans:
        base.append(off - a)
        off += b - a
    base = torch.tensor(base, device=DEV)
    win = pos[:, None] - (WIN - 1) + torch.arange(WIN, device=DEV)
    lo = torch.tensor([a for a, _ in spans], device=DEV)[rid][:, None]
    if hole:  # a bounded replay's floor: request 0 reads no window position below 20 rows before its first row
        lo = torch.where(rid[:, None] == 0, lo + WIN - 20, lo)
    ok = (win >= 0) & (win >= lo)
    swa_rows = torch.where(ok, flat[(base[rid][:, None] + win).clamp(0, total - 1)], -1)
    main_pool = main_table = topk = visible = None
    if ratio:
        rpp = WIN // ratio
        ncomp = max(h + k for h, k in reqs) // ratio + 1
        blocks = ncomp // rpp + 2
        main_pool = csa2_pack_rows(
            torch.randn(nreq * blocks * rpp, D, generator=gen, device=DEV), "main"
        ).view(nreq * blocks, rpp, 288)
        main_table = (
            torch.randperm(nreq * blocks, generator=gen, device=DEV).int().view(nreq, blocks)
        )
        if hole:
            main_table[0, 1] = -1
        visible = ((pos + 1) // ratio).long()
        cols = torch.arange(ncomp, device=DEV)
        draw = torch.rand(n, ncomp, generator=gen, device=DEV)
        draw = draw.masked_fill(cols[None, :] >= visible[:, None], -1.0)
        top = draw.topk(min(TOPK, ncomp), dim=-1)
        topk = torch.where(top.values >= 0, top.indices, 2**30).sort(-1).values
        topk = torch.where(topk == 2**30, -1, topk).int()
        if topk.shape[1] < TOPK:
            topk = torch.nn.functional.pad(topk, (0, TOPK - topk.shape[1]), value=-1)
    if empty:
        swa_rows[-1] = -1
        if topk is not None:
            topk[-1] = -1
    q = torch.randn(n, H, D, generator=gen, device=DEV).bfloat16()
    sink = torch.randn(H, generator=gen, device=DEV)
    return (
        q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, SCALE,
    )  # fmt: skip
