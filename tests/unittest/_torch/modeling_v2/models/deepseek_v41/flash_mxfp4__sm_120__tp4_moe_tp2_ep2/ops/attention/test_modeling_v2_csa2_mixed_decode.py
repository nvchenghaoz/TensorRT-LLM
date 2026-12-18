# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mixed-cache sparse decode attention of generation steps (`ops/attention/csa2_mixed_decode`) against its
references: `csa2_main_slots` (the selections mapped through the owner's page table, bit for bit) and
`csa2_mixed_decode` (the fp32 sink attention over the dequantized rows).

Band of the decode: the dequantized rows are exact in bf16 and the QK products exact with FP32 accumulation; the
kernel rounds the probabilities to bf16 for PV (2^-9 relative each), merges fp32 split partials in its own order and
rounds each output once to bf16. An output element is a probability-weighted mean of unit-scale values, so those
errors are a few 2^-9 of the row's largest output: 12 units of 2^-8 of each 512-wide row's largest magnitude per
element and 3 units relative RMS (the FA2 path's band, `test_modeling_v2_csa2_fa2_attention.py`, the same derivation).
A query that reads no row returns exactly zero (the sink's value).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
    # before the target import, which loads the sm_120 native library
    pytest.skip("sm_120 (RTX PRO 6000): the target's mixed decode", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_lowm_wo_a import (  # noqa: E501
        MAX_ROWS as LOWM_WO_A_MAX_ROWS,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_mixed_decode import (  # noqa: E501
        csa2_main_slots,
        csa2_mixed_decode,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)

H, D, WIN, TOPK = 16, 512, 128, 512  # 64 heads over TP4; window 128; index top-k 512


@pytest.mark.parametrize(
    "cell", csa2_main_slots.CELLS, ids=[c.why[:44] for c in csa2_main_slots.CELLS]
)
def test_main_slots_cells(cell, certifying):  # noqa: F811
    """One decode row per request at its history's end: the selections are random compressed positions below and
    past the visible length (and -1 padding), the owner's pages shuffled; the request ids and visible lengths are
    strided views (every other element of a longer tensor). `hole` unmaps a page and makes the pool one page short of
    the table, so its last page maps past the pool; there a negative request id is refused (it would index another
    row of the table)."""
    certifying(csa2_main_slots)
    s, gen = cell.spec, gen_for(cell)
    hist, ratio = s["hist"], s["ratio"]
    nreq, rpp = len(hist), WIN // ratio
    pos = torch.tensor(hist, device=DEV)
    visible = (pos + 1) // ratio
    ncomp = int(visible.max())
    blocks = ncomp // rpp + 2
    table = torch.randperm(nreq * blocks, generator=gen, device=DEV).int().view(nreq, blocks)
    capacity = nreq * blocks * rpp
    if s.get("hole"):
        table[0, 1] = -1
        capacity -= rpp  # the last page lies past the pool
    topk = torch.randint(0, ncomp + 40, (nreq, TOPK), generator=gen, device=DEV, dtype=torch.int32)
    topk[:, TOPK - 64 :] = -1
    rid = torch.arange(nreq, device=DEV).repeat_interleave(2)[::2]
    visible = visible.repeat_interleave(2)[::2]
    got = csa2_main_slots(topk, table, rid, visible, rpp, capacity)
    ref = csa2_main_slots.reference(topk, table, rid, visible, rpp, capacity)
    assert got.dtype == torch.int32 and torch.equal(got, ref)
    if s.get("hole"):
        with validating(csa2_main_slots), pytest.raises(AssertionError, match="row of the table"):
            csa2_main_slots(topk, table[1:], rid - 1, visible, rpp, capacity)


def _slots(n, width, rows, gen, holes):
    """int32 `[n, width]`: distinct random pool rows per query; `holes`: a quarter masked, the last query none, and
    no slot names row 0 (the test fills it with NaN bytes)."""
    first = 1 if holes else 0
    slots = torch.stack(
        [torch.randperm(rows - first, generator=gen, device=DEV)[:width] + first for _ in range(n)]
    ).int()
    if holes:
        slots = torch.where(torch.rand(n, width, generator=gen, device=DEV) < 0.25, -1, slots)
        slots[-1] = -1
    return slots.contiguous()


@pytest.mark.parametrize(
    "cell", csa2_mixed_decode.CELLS, ids=[c.why[:44] for c in csa2_mixed_decode.CELLS]
)
def test_decode_cells(cell, certifying):  # noqa: F811
    certifying(csa2_mixed_decode)
    s, gen = cell.spec, gen_for(cell)
    n, k, holes = s["n"], s["main"], s.get("holes", False)
    swa_rows, main_rows = n * 40 + WIN, n * 64 + TOPK
    swa_pool = csa2_pack_rows(torch.randn(swa_rows, D, generator=gen, device=DEV), "swa")
    swa_slots = _slots(n, WIN, swa_rows, gen, holes)
    main_pool = main_slots = None
    if k:
        main_pool = csa2_pack_rows(torch.randn(main_rows, D, generator=gen, device=DEV), "main")
        main_slots = _slots(n, k, main_rows, gen, holes)
    if holes:
        # an unreferenced row of NaN bytes in each pool: a masked slot must read nothing from it (op and reference)
        swa_pool[0] = 0x7F
        if k:
            main_pool[0] = 0x7F
    q = torch.randn(n, H, D, generator=gen, device=DEV).bfloat16()
    sink = torch.randn(H, generator=gen, device=DEV)
    scale = D**-0.5
    # the flag the Target passes: at 1..8 rows the next launch is `csa2_lowm_wo_a`
    merge_trigger_first = n <= LOWM_WO_A_MAX_ROWS
    got = csa2_mixed_decode(
        q,
        sink,
        swa_pool,
        swa_slots,
        main_pool,
        main_slots,
        scale,
        merge_trigger_first=merge_trigger_first,
    )
    ref = csa2_mixed_decode.reference(q, sink, swa_pool, swa_slots, main_pool, main_slots, scale)
    assert got.dtype == torch.bfloat16 and got.shape == q.shape
    assert_within_ulp(got, ref, element_ulp=12, rms_ulp=3)
    if holes:
        assert bool(got.isfinite().all()), "no masked slot reads the NaN row"
        assert not bool(got[-1].any()), "a query that reads no row returns the sink's zero value"
