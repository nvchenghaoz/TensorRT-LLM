# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's one-shot Lamport all-reduce (`ops/comm/lamport_allreduce`) on 4 ranks: every cell, with its PDL
dependents released early and at completion, against the op's reference (the FP32 rank-order sum of every rank's bf16
partial, rounded once to bf16): within one bf16 step. The engine module is built once per process with
`AllReduceStrategy.ONESHOT`, as the target builds it at load time. Needs 4 visible sm_120 GPUs with peer access; run
under the repo's `mpi_pool_executor` fixture."""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed.ops import AllReduceStrategy
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.comm.lamport_allreduce import (  # noqa: E501
    lamport_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.comm.engine_comm import (
    engine_allreduce_create,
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

_ALLREDUCE: dict = {}


def _input(rank, rows, width, salt):
    g = torch.Generator(device="cuda").manual_seed(1000 * salt + rank)
    return torch.randn(rows, width, generator=g, device="cuda").to(torch.bfloat16)


def _rank_body(world, spec):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        ar = _ALLREDUCE.get(world)
        if ar is None:  # one module per process, as the target builds it at load time
            ar = _ALLREDUCE[world] = engine_allreduce_create(
                Mapping(world_size=world, tp_size=world, rank=rank),
                AllReduceStrategy.ONESHOT,
                torch.bfloat16,
            )
        for early in (spec["early"], not spec["early"]):
            for salt in range(3):
                xs = [_input(r, spec["rows"], spec["width"], salt) for r in range(world)]
                assert lamport_allreduce.is_valid(ar, xs[rank], early)
                ar.reference_inputs = xs
                got = lamport_allreduce(ar, xs[rank], early)
                want = lamport_allreduce.reference(ar, xs[rank], early)
                torch.testing.assert_close(got.float(), want.float(), rtol=8e-3, atol=1e-2)
        torch.cuda.synchronize()
    except Exception:
        traceback.print_exc()
        raise
    return True


_CELLS = lamport_allreduce.CELLS
assert {c.spec["world"] for c in _CELLS} == {4}


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:40] for c in _CELLS])
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_certified_cells(mpi_pool_executor, cell):
    """Every cell of `lamport_allreduce` on four ranks, its dependents released early and at completion."""
    world = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_rank_body, *zip(*[(world, cell.spec)] * world))
    for r in results:
        assert r is True
