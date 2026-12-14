# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the shared_tp_mx entry: this rank's shared-expert piece at 9..128 rows (dual split-K GEMV with the
SwiGLU folded into its reduce, then the down GEMV, all on the native block-scaled MMA) as a bf16 partial, against
the fp64 product of the dequantized weights and the quantized activations, rounded to bf16 as the kernel stores it.

The operands are the target's own: `_SharedExpert.post_load` builds them from the piece as the target holds it (the
576-row piece zero-padded to 640, E4M3 codes of standard deviation 32 with per-row 1x128 power-of-two scales
2**[-14, -10)), so the test also covers the load-time views and the per-32-column restatement of the scales. The
activations are bf16 of standard deviation 1. Gate: relative L2 error at most 3e-3: the 1e-3 band the earlier sm_120
implementation measured for these kernels against this reference before the output rounding (every product exact,
fp32 accumulation in another order, the bf16 / E4M3 roundings at the same places), plus one bf16 step (2^-8
relative) where the two round to neighbours. The folded reduce's counters are back at 0 after the launches.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = [
    ".",
    "../../..",
    "../../../../..",
]  # _sm120_moe_inputs; _v41_util; _validating
from _sm120_moe_inputs import rel_l2  # noqa: E402
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe import (  # noqa: E501
    shared_tp,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.shared_tp_mx import (  # noqa: E501
    shared_tp_mx,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's ported shared-expert kernels",
)


def _piece(s, gen):
    """The target's `_SharedExpert` of one rank, filled with a random piece and prepared by its `post_load`."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.modeling import (  # noqa: E501
        _SharedExpert,
    )

    h, part, pp = s["hidden"], s["part"], s["part_p"]
    se = _SharedExpert(h, 4 * part, s["limit"], tp=4).to(DEV)
    assert se.part == part and se.part_p == pp

    def proj(rows, k, live_rows=None, live_cols=None):
        w = (torch.randn(rows, k, generator=gen, device=DEV) * 32).clamp(-448, 448)
        if live_rows is not None:
            w[live_rows:] = 0
        if live_cols is not None:
            w[:, live_cols:] = 0
        exps = torch.randint(-14, -10, (rows, k // 128), generator=gen, device=DEV).float()
        return w.to(torch.float8_e4m3fn), torch.exp2(exps)

    gate, gs = proj(pp, h, live_rows=part)
    up, us = proj(pp, h, live_rows=part)
    w2, s2 = proj(h, pp, live_cols=part)
    se.w13.data.copy_(torch.cat([gate, up]))
    se.w13_s.data.copy_(torch.cat([gs, us]))
    se.w2.data.copy_(w2)
    se.w2_s.data.copy_(s2)
    counters = torch.zeros(shared_tp.COUNTER_WORDS, dtype=torch.int32, device=DEV)
    se.post_load(SimpleNamespace(shared_counters=counters))
    return se


@pytest.mark.parametrize("cell", shared_tp_mx.CELLS, ids=[c.why[:44] for c in shared_tp_mx.CELLS])
def test_shared_tp_mx_cells(cell, certifying):  # noqa: F811
    certifying(shared_tp_mx)
    s = cell.spec
    gen = gen_for(cell)
    se = _piece(s, gen)
    x = torch.randn(s["m"], s["hidden"], generator=gen, device=DEV).bfloat16()
    args = (x, *se.mid, s["limit"], se.counters)
    y = shared_tp_mx(*args)
    ref = shared_tp_mx.reference(*args)
    assert y.dtype == torch.bfloat16 and y.shape == (s["m"], s["hidden"])
    assert rel_l2(y, ref) <= 3e-3, rel_l2(y, ref)
    torch.cuda.synchronize()
    assert not bool(se.counters.any()), "the folded reduce left a counter set"
