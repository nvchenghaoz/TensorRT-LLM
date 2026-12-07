# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's CUDA-IPC collectives (`ops/comm/ipc_comm`: `ipc_allreduce`, `ipc_allgather_rows`) on 2 and 4
GPUs.

Each case spawns one process per rank with an NCCL torch.distributed group, sets the workspace up with
`ipc_workspace(group=...)` and checks against the ops' references (every rank's input from `dist.all_gather`):
  * every cell of both ops, bitwise: the all-reduce is the rank-order FP32 sum of the bf16 partials with one
    rounding (exact arithmetic, so no band), and within one bf16 step of NCCL's FP32 all-reduce of the same values;
    the all-gather moves bits and equals `all_gather_into_tensor`;
  * CUDA graphs: several row counts captured, replayed in a fixed interleaved order (the same on every rank) with
    eager calls between them, bitwise every time (the per-block epochs advance across replays and eager calls alike);
  * the epochs' 2^32 wraparound: the epochs seeded just below it, then calls across it, bitwise.
"""

import os
import socket
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4])
)  # _validating (tests/unittest/_torch/modeling_v2)

_TARGET = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2"
HIDDEN = 5120


def _comm():
    import importlib

    return importlib.import_module(f"{_TARGET}.ops.comm.ipc_comm")


def _library_built() -> bool:
    try:
        import importlib

        return hasattr(importlib.import_module(_TARGET).native_ops, "ipc_sum_bf16")
    except Exception:  # noqa: BLE001 - the family library or the target is not built here
        return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gather(x: torch.Tensor, world: int) -> list:
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return parts


def _check_sum(c, ws, x, got, world):
    """`got` is the op's reference of every rank's `x` bitwise, and NCCL's FP32 all-reduce within one bf16 step."""
    ws.reference_inputs = _gather(x, world)
    assert torch.equal(got, c.ipc_allreduce.reference(ws, x)), tuple(x.shape)
    nccl = x.float()
    dist.all_reduce(nccl)
    # one rounding of the bf16 result (2^-8 relative), plus FP32 reorder error of 4 terms of |x| <~ 5
    torch.testing.assert_close(got.float(), nccl, rtol=2.0**-8, atol=1e-5)


def _check_gather(c, ws, x, got, world):
    ws.reference_inputs = _gather(x, world)
    assert torch.equal(got, c.ipc_allgather_rows.reference(ws, x)), tuple(x.shape)
    ref = torch.empty_like(got)
    dist.all_gather_into_tensor(ref, x)
    assert torch.equal(got, ref), tuple(x.shape)


def _case_cells(c, ws, rank, world):
    from _validating import validating

    dev = torch.device("cuda", rank)
    for cell in c.ipc_allreduce.CELLS:
        s = cell.spec
        g = torch.Generator(device=dev).manual_seed(cell.seed_base() + rank)
        for _ in range(2):  # twice: the second call runs on the other parity region
            x = torch.randn(s["rows"], s["width"], device=dev, generator=g).bfloat16()
            with validating(c.ipc_allreduce):
                got = c.ipc_allreduce(ws, x)
            _check_sum(c, ws, x, got, world)
    for cell in c.ipc_allgather_rows.CELLS:
        s = cell.spec
        g = torch.Generator(device=dev).manual_seed(cell.seed_base() + rank)
        for _ in range(2):
            x = torch.randint(
                -(2**31),
                2**31 - 1,
                (s["rows"], s["cols"]),
                device=dev,
                generator=g,
                dtype=torch.int32,
            )
            with validating(c.ipc_allgather_rows):
                got = c.ipc_allgather_rows(ws, x)
            _check_gather(c, ws, x, got, world)


def _case_graph(c, ws, rank, world):
    dev = torch.device("cuda", rank)
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rows in (2, 8, 32):
            x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            idx = torch.zeros(-(-rows // world), 512, dtype=torch.int32, device=dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = (c.ipc_allreduce(ws, x), c.ipc_allgather_rows(ws, idx))
            graphs[rows] = (graph, x, idx, out)
    torch.cuda.current_stream().wait_stream(stream)
    for step, rows in enumerate((2, 8, 32, 8, 2, 32, 32, 8)):  # the same order on every rank
        graph, x, idx, (red, gat) = graphs[rows]
        g = torch.Generator(device=dev).manual_seed(100 * step + rank)
        x.copy_(torch.randn(x.shape, device=dev, generator=g))
        idx.copy_(torch.randint(0, 1 << 30, idx.shape, device=dev, generator=g, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        _check_sum(c, ws, x, red, world)
        _check_gather(c, ws, idx, gat, world)
        e = torch.randn(
            1 + step % 3, HIDDEN, device=dev, generator=g
        ).bfloat16()  # an eager call between replays
        _check_sum(c, ws, e, c.ipc_allreduce(ws, e), world)


def _case_wraparound(c, ws, rank, world):
    native = __import__(_TARGET, fromlist=["native_ops"]).native_ops
    dev = torch.device("cuda", rank)
    torch.cuda.synchronize()
    dist.barrier()
    native.ipc_comm_seed_epoch(ws.id, (1 << 32) - 3)
    dist.barrier()
    g = torch.Generator(device=dev).manual_seed(rank)
    for step in range(6):
        rows = (1, 8, 32)[step % 3]
        x = torch.randn(rows, HIDDEN, device=dev, generator=g).bfloat16()
        _check_sum(c, ws, x, c.ipc_allreduce(ws, x), world)
        t = torch.full((4, 4), rank * 10 + step, dtype=torch.int32, device=dev)
        _check_gather(c, ws, t, c.ipc_allgather_rows(ws, t), world)


CASES = {"cells": _case_cells, "graph": _case_graph, "wraparound": _case_wraparound}


def _worker(rank, world, port, case):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TLLM_DISABLE_MPI"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
        device_id=torch.device("cuda", rank),
    )
    ws = None
    try:
        c = _comm()
        ws = c.ipc_workspace(group=dist.group.WORLD, hidden=HIDDEN)
        assert ws is not None and ws.world == world and ws.rank == rank
        with torch.inference_mode():
            CASES[case](c, ws, rank, world)
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if ws is not None:
            ws.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("world", [2, 4])
def test_ipc_comm(world, case):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    if any(torch.cuda.get_device_capability(d) != (12, 0) for d in range(world)):
        pytest.skip("sm_120 (RTX PRO 6000)")
    if any(
        not torch.cuda.can_device_access_peer(a, b)
        for a in range(world)
        for b in range(world)
        if a != b
    ):
        pytest.skip("needs GPU peer access between all ranks")
    if not _library_built():
        pytest.skip("the target's native library (csrc/ipcComm*) is not built")
    mp.spawn(_worker, args=(world, _free_port(), case), nprocs=world, join=True)
