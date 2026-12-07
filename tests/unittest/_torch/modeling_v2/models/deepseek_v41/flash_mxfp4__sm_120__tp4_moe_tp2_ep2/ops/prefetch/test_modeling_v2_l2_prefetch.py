# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The L2 weight prefetch (`ops/prefetch/l2_prefetch`): hints that must leave every byte unchanged.

* `l2_prefetch` and `l2_prefetch_experts` on their cells (tensors of the TP4 rank's real shapes): each returns its
  reference's nothing and every tensor it covers, and the routing record, are bitwise unchanged;
* `l2_prefetch_table` (the load-time table both sites walk) covers exactly the planned byte ranges: a contiguous
  tensor's span from its 128-byte line, a row-strided K slice as whole rows and nothing between them, views of a fused
  weight listed once. A wrong range would prefetch bytes outside the weights.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.prefetch import (  # noqa: E501
    l2_prefetch as _pf,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.prefetch.l2_prefetch import (  # noqa: E501
    l2_prefetch,
    l2_prefetch_experts,
    l2_prefetch_table,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="sm_120 (RTX PRO 6000)",
)


def _bytes(gen, *shape) -> torch.Tensor:
    return torch.randint(0, 256, shape, generator=gen, device=DEV, dtype=torch.uint8)


def _tensors(kind: str, gen) -> list:
    """A site's tensors at the TP4 rank's shapes (as bytes; the prefetch reads only addresses)."""
    if kind == "attn":
        qkv, qb_i = _bytes(gen, 1792, 5120), _bytes(gen, 8192 + 4096, 1280)
        return [
            _bytes(gen, 3, 20480, 64),  # the boundary's split mixer weight
            _bytes(gen, 1024, 10240),  # the compressor's value | gate (bf16)
            qkv[:1280], qkv[1280:], qkv,  # views of the fused Q-A | KV, then the fused weight
            _bytes(gen, 40, 160),  # a 32x32 scale table
            qb_i, _bytes(gen, 2048, 4096), _bytes(gen, 5120, 2048),  # Q-B | index Q-B, O-A, O-B
        ]  # fmt: skip
    return [
        _bytes(gen, 384, 10240),  # the router weight (bf16)
        _bytes(gen, 384 * 4)[1:],
        _bytes(
            gen, 1280, 5120
        ),  # the shared expert's padded gate | up piece (e4m3) and its fp32 1x128 scales
        _bytes(gen, 1280, 160),
        _bytes(gen, 5120, 640),  # its down piece and scales
        _bytes(gen, 5120, 20),
    ]


@pytest.mark.parametrize("cell", l2_prefetch.CELLS, ids=[c.why[:40] for c in l2_prefetch.CELLS])
def test_l2_prefetch_cells(cell, certifying):  # noqa: F811
    certifying(l2_prefetch)
    tensors = _tensors(cell.spec["kind"], gen_for(cell))
    before = [t.clone() for t in tensors]
    table = l2_prefetch_table(tensors, DEV)
    assert l2_prefetch(table) is None and l2_prefetch.reference(table) is None
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(before, tensors)), "a prefetch writes nothing"


@pytest.mark.parametrize(
    "cell", l2_prefetch_experts.CELLS, ids=[c.why[:40] for c in l2_prefetch_experts.CELLS]
)
def test_l2_prefetch_experts_cells(cell, certifying):  # noqa: F811
    certifying(l2_prefetch_experts)
    gen = gen_for(cell)
    t, p, local, e0 = cell.spec["t"], cell.spec["p"], 192, 192
    w13, s13 = _bytes(gen, local, 2304, 2560), _bytes(gen, local, 2304 * 160)
    rec = torch.randint(0, 384, (t * 6,), generator=gen, device=DEV, dtype=torch.int32)
    rec[::7] = -1  # unrecorded picks
    before = [x.clone() for x in (w13, s13, rec)]
    args = (rec, t * 6, e0, (w13, s13), p)
    assert l2_prefetch_experts(*args) is None and l2_prefetch_experts.reference(*args) is None
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(before, (w13, s13, rec))), (
        "a prefetch writes nothing"
    )


def test_table_covers_the_planned_bytes():
    gen = torch.Generator(device=DEV).manual_seed(3)
    fused, other = _bytes(gen, 4096, 2048), _bytes(gen, 4096, 2048)
    small = _bytes(gen, 12000)[12:]  # not line-aligned
    k_slice = other[:, 256:768]  # row-strided
    tensors = [fused[:1024], fused[1024:], fused, k_slice, small]
    rows = _pf.plan(tensors)
    contiguous = [(a, a + nb) for a, nb, nr, _ in rows if nr == 1]
    assert all(a % _pf.LINE == 0 and 0 < b - a <= _pf.CHUNK for a, b in contiguous)
    merged = []
    for a, b in contiguous:
        if merged and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    lo = small.data_ptr() - small.data_ptr() % _pf.LINE
    assert merged == [
        (fused.data_ptr(), fused.data_ptr() + fused.nbytes),
        (lo, small.data_ptr() + small.nbytes),
    ], "the fused weight once, as one span, then the small tensor from its line"
    stride = k_slice.stride(0)
    spans = sorted(
        (a + r * st, a + r * st + nb) for a, nb, nr, st in rows if nr > 1 for r in range(nr)
    )
    assert spans == [
        (k_slice.data_ptr() + r * stride, k_slice.data_ptr() + r * stride + 512)
        for r in range(k_slice.shape[0])
    ], "the K slice: every row's 512 bytes, nothing between rows"
    assert l2_prefetch_table(tensors, DEV).tolist() == [list(r) for r in rows]
