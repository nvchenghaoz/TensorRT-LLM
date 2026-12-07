# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's overlapped MoE all-reduce (`ops/comm/moe_allreduce`) on 4 ranks: every cell, called repeatedly
with the cells interleaved on one workspace (step parity and the per-layout regions), against the op's reference (the
FP32 rank-order sum of every rank's `bf16(y + add)`): bit-equal, and the column-block flags it consumed are cleared.
The fused kernel's flags are raised by hand before each call (the producer's side is
`dsv4_fused_router_sm12x_moe`'s test). Needs 4 visible sm_120 GPUs with peer access; run under the repo's
`mpi_pool_executor` fixture."""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe import (  # noqa: E501
    routed_decode,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.comm.moe_allreduce import (  # noqa: E501
    MoeAllreduceWorkspace,
    moe_allreduce,
)
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or torch.cuda.get_device_capability() != (12, 0),
        reason="needs 4 sm_120 GPUs",
    ),
]


def _input(rank, rows, hidden, salt):
    g = torch.Generator(device="cuda").manual_seed(1000 * salt + rank)
    y = torch.randn(rows, hidden, generator=g, device="cuda").to(torch.bfloat16)
    return y, (0.25 * torch.randn(rows, hidden, generator=g, device="cuda")).to(torch.bfloat16)


def _rank_body(world, specs):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        hidden = specs[0]["hidden"]
        ws = MoeAllreduceWorkspace(Mapping(world_size=world, tp_size=world, rank=rank), hidden)
        sync = routed_decode.make_sync_workspace(torch.device("cuda", rank))
        flags = sync[routed_decode.NB_FLG : routed_decode.NB_FLG + hidden // 128]
        for salt in range(3):
            for spec in specs + specs[::-1]:  # every layout twice per round, in both orders
                parts = [_input(r, spec["rows"], hidden, salt) for r in range(world)]
                ws.reference_inputs = [(y.clone(), a.clone()) for y, a in parts]
                y, add = parts[rank]
                assert moe_allreduce.is_valid(ws, y, add, sync)
                want = moe_allreduce.reference(ws, y, add, sync)
                flags.fill_(1)  # the fused kernel's side: every column block complete
                got = moe_allreduce(ws, y, add, sync)
                torch.cuda.synchronize()
                assert torch.equal(got, want), (
                    f"rows {spec['rows']}: all-reduce differs from the reference"
                )
                assert torch.equal(
                    y, (ws.reference_inputs[rank][0].float() + add.float()).to(torch.bfloat16)
                )
                assert not bool(sync.any()), "column-block flags left set"
    except Exception:
        traceback.print_exc()
        raise
    return True


_CELLS = moe_allreduce.CELLS
assert {c.spec["world"] for c in _CELLS} == {4}


@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_certified_cells(mpi_pool_executor):
    """Every cell of `moe_allreduce` on four ranks, interleaved on one workspace."""
    world = mpi_pool_executor.num_workers
    specs = [c.spec for c in _CELLS]
    results = mpi_pool_executor.map(_rank_body, *zip(*[(world, specs)] * world))
    for r in results:
        assert r is True
