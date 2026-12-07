# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-size tensor-parallel collectives over CUDA IPC slabs on PCIe P2P, one kernel per call (native code in
``csrc/ipcComm*``, ported from the cz-inference-engine DeepSeek-V4.1 recipe's ``ipc_bf16`` kernels).

On a PCIe node the engine's AUTO all-reduce runs NCCL, and its one-shot Lamport kernel needs a shared fix to run at
all; these collectives are this target's own. One workspace per rank (``ipc_workspace``, set up at load): one IPC slab
per rank, ``[flags | parity-0 region | parity-1 region]``, that peers push into (posted writes, never remote reads),
and per-block epochs in device memory, so CUDA-graph replays and eager calls advance them alike.

* ``ipc_allreduce``: the sum of this rank's bf16 partial on the BF16 wire, ``bf16_rn(((x0 + x1) + x2) + x3)`` with
  FP32 adds in rank order and one rounding: the same bits on every rank. One-shot below ``IPC_TWO_SHOT_ROWS`` rows,
  two-shot (one destination per CTA) from there.
* ``ipc_allgather_rows``: every rank's rows in rank order (a byte copy on the same slabs and epochs).

Every rank must issue the same sequence of calls on a workspace (same ops, row counts and modes, in stream order on
one stream): every rank of the attention-TP group holds the same tokens, and the target picks the collectives by the
step's token count against load-time boundaries, so its ranks issue identical sequences, eager and replayed alike.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ... import native_ops

IPC_MAX_ROWS = 128  # rows (decode batch x tokens) a workspace serves
IPC_TWO_SHOT_ROWS = (
    8  # the all-reduce is two-shot (one destination per CTA) from this many rows, one-shot below
)
_CHUNKS = 16  # grid (W - 1) x chunks, the recipe's served configuration
_THREADS = 128
_TIMEOUT_S = 30.0  # a peer silent this long traps the kernel (diagnostic printf first) instead of hanging the job
_WORLDS = (2, 4, 8)


class _Exchange:
    """Host all-gather / barrier over the TP group: TensorRT-LLM's ``Distributed`` for a Mapping (MPI or torch, the
    same path ``IpcMemory.open_ipc_memory`` uses for its handles), else a ``torch.distributed`` group (tests)."""

    def __init__(self, mapping=None, group=None):
        if mapping is not None:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            self._dist, self._group = Distributed.get(mapping), None
            self.rank, self.size = int(mapping.tp_rank), int(mapping.tp_size)
        else:
            import torch.distributed as dist

            self._dist, self._group = None, group
            self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)

    def allgather(self, obj: Any) -> List[Any]:
        if self._dist is not None:
            return list(self._dist.tp_allgather(obj))
        import torch.distributed as dist

        out = [None] * self.size
        dist.all_gather_object(out, obj, group=self._group)
        return out

    def barrier(self) -> None:
        if self._dist is not None:
            self._dist.tp_barrier()
        else:
            import torch.distributed as dist

            dist.barrier(group=self._group)


@dataclass(eq=False)
class IpcWorkspace:
    """One rank's view of the group's IPC workspace (``ipc_workspace``): the native registry id, the group geometry
    and the capacities, in elements of the all-reduce (``one_cap`` one-shot, ``two_cap`` two-shot) and in 16-byte
    units of one parity region (``region16``, the all-gather's bound: ``world`` slots of one rank's bytes)."""

    id: int
    rank: int
    world: int
    hidden: int
    max_rows: int
    one_cap: int
    two_cap: int
    region16: int
    device: int
    own: int = 0  # this rank's slab
    opened: List[int] = field(default_factory=list)  # the peers' slabs, opened here
    exchange: Optional[_Exchange] = None

    def fits_gather(self, nbytes_per_rank: int) -> bool:
        """Whether ``ipc_allgather_rows`` takes ``nbytes_per_rank`` bytes from every rank (16-byte units, ``world``
        of them in one parity region)."""
        return (
            0 < nbytes_per_rank
            and nbytes_per_rank % 16 == 0
            and (nbytes_per_rank // 16) * self.world <= self.region16
        )

    def close(self) -> None:
        """Collective (every rank): release the workspace. Every CUDA graph that captured a call on it must be
        destroyed first (its kernels bake in the slab and epoch pointers)."""
        if self.exchange is None:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            self.exchange.barrier()
            native_ops.ipc_comm_destroy(self.id)
            for p in self.opened:
                native_ops.ipc_comm_slab_free(p, True)
            self.exchange.barrier()  # every peer closed its mapping of our slab
            native_ops.ipc_comm_slab_free(self.own, False)
        self.exchange, self.opened = None, []


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def _region16(max_rows: int, hidden: int, world: int) -> int:
    """16-byte units per parity region: one-shot needs W slots of n, two-shot 2 W shards of n / W."""
    return _ceil(max(world, 2) * _ceil(max_rows * hidden, 8), 64) * 64


def _off_reason(mapping, world: int) -> Optional[str]:
    if world not in _WORLDS:
        return f"tp_size {world} (the IPC collectives serve 2, 4 or 8 ranks)"
    if mapping is not None:
        if mapping.is_multi_node():
            return "multi-node TP"
        if getattr(mapping, "enable_attention_dp", False):
            return "attention DP"
    return None


def _peer_access_ok(ex: _Exchange, mapping, device: int) -> Tuple[bool, str]:
    """Collective: whether every rank's GPU reaches every peer's over P2P, agreed by all ranks."""
    mine, why = True, ""
    if mapping is not None:
        from tensorrt_llm._ipc_utils import can_access_peer

        try:
            mine = bool(can_access_peer(mapping))
        except Exception as error:  # noqa: BLE001 - any failure means no IPC route
            mine, why = False, repr(error)
    else:
        every = ex.allgather((socket.gethostname(), device))
        devices = [e[1] for e in every]
        if len({e[0] for e in every}) != 1:
            mine, why = False, "ranks on several hosts"
        elif len(set(devices)) != len(devices) or max(devices) >= torch.cuda.device_count():
            mine, why = False, f"devices {devices} not distinct local GPUs"
        else:
            bad = [
                d
                for d in devices
                if d != device and not torch.cuda.can_device_access_peer(device, d)
            ]
            if bad:
                mine, why = False, f"no P2P from GPU {device} to {bad}"
    every = ex.allgather((mine, why))
    fails = [f"rank {r}: {e[1] or 'no peer access'}" for r, e in enumerate(every) if not e[0]]
    return not fails, "; ".join(fails)


def _self_check(ws: IpcWorkspace) -> List[str]:
    """One eager call per kernel with exactly representable inputs (every rank, same calls); the names that came out
    wrong on this rank. Advances every block's epoch identically on every rank."""
    dev = torch.device("cuda", ws.device)
    w, r, h = ws.world, ws.rank, ws.hidden
    wrong = []
    for rows in sorted({1, IPC_TWO_SHOT_ROWS}):
        if rows > ws.max_rows:
            continue
        base = (torch.arange(rows * h, device=dev) % 7).float().view(rows, h)
        x = ((base + (r + 1)) * 0.5).to(torch.bfloat16)
        want = (base * (0.5 * w) + 0.25 * w * (w + 1)).to(torch.bfloat16)
        if not torch.equal(ipc_allreduce(ws, x), want):
            wrong.append(f"all-reduce of {rows} rows")
    g = torch.full((4, 4), r, dtype=torch.int32, device=dev)
    want_g = (
        torch.arange(w, dtype=torch.int32, device=dev).repeat_interleave(4)[:, None].expand(-1, 4)
    )
    if not torch.equal(ipc_allgather_rows(ws, g), want_g):
        wrong.append("all-gather")
    torch.cuda.synchronize(dev)
    return wrong


def ipc_workspace(
    mapping=None, *, hidden: int, max_rows: int = IPC_MAX_ROWS, group=None
) -> Optional[IpcWorkspace]:
    """The tensor-parallel group's IPC workspace, or None (on every rank) where the group cannot serve it: no peer
    access between its GPUs, a world size other than 2, 4 or 8, multi-node TP, attention DP.

    A setup helper, not an op: collective over the group (``mapping``'s TP group through TensorRT-LLM's
    ``Distributed``, or a ``torch.distributed`` ``group`` in tests), called once by every rank with the same
    arguments at load time (``post_load``), never under a CUDA-graph capture. It allocates and zeroes this rank's
    slab, exchanges the IPC handles, opens the peers' slabs, registers the workspace, loads every kernel (no lazy
    module load inside a capture) and runs an eager bitwise self-check on every rank; the ranks agree on the outcome.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "ipc_workspace: set the workspace up at load, never inside a CUDA-graph capture"
        )
    if mapping is not None:
        world = int(mapping.tp_size)
    else:
        import torch.distributed as dist

        world = dist.get_world_size(group) if dist.is_initialized() else 1
    reason = _off_reason(mapping, world)
    if reason is not None:
        logger.info(f"[ipc_comm] IPC collectives off: {reason}")
        return None
    hidden, max_rows = int(hidden), int(max_rows)
    if hidden <= 0 or hidden % 8 or not 0 < max_rows <= 4096:
        raise ValueError(f"ipc_workspace: hidden {hidden}, max_rows {max_rows}")
    dev = torch.cuda.current_device()
    with torch.cuda.device(dev):
        ex = _Exchange(mapping, group)
        ok, why = _peer_access_ok(ex, mapping, dev)
        if not ok:
            logger.warning(f"[ipc_comm] IPC collectives off: {why}")
            return None
        region16 = _region16(max_rows, hidden, ex.size)
        nbytes = int(native_ops.ipc_comm_flags_bytes()) + 2 * region16 * 16
        own = int(native_ops.ipc_comm_slab_alloc(nbytes))
        handles = ex.allgather(bytes(native_ops.ipc_comm_slab_handle(own).tolist()))
        opened, slabs, err = [], [], ""
        try:
            for q, hq in enumerate(handles):
                if q == ex.rank:
                    slabs.append(own)
                else:
                    p = int(
                        native_ops.ipc_comm_slab_open(torch.tensor(list(hq), dtype=torch.uint8))
                    )
                    opened.append(p)
                    slabs.append(p)
        except RuntimeError as error:
            err = repr(error)
        every = ex.allgather(err)
        if any(every):
            for p in opened:
                native_ops.ipc_comm_slab_free(p, True)
            ex.barrier()
            native_ops.ipc_comm_slab_free(own, False)
            why = "; ".join(f"rank {r}: {e}" for r, e in enumerate(every) if e)
            logger.warning(f"[ipc_comm] IPC collectives off: opening the peers' slabs: {why}")
            return None
        wid = int(
            native_ops.ipc_comm_create(slabs, ex.rank, region16, _CHUNKS, _THREADS, _TIMEOUT_S)
        )
        one_cap, two_cap = (int(v) for v in native_ops.ipc_comm_capacity(wid))
        native_ops.ipc_comm_preload(ex.size)
        torch.cuda.synchronize()
        ex.barrier()
        ws = IpcWorkspace(
            wid,
            ex.rank,
            ex.size,
            hidden,
            max_rows,
            one_cap,
            two_cap,
            region16,
            dev,
            own,
            opened,
            ex,
        )
        wrong = ex.allgather(_self_check(ws))
        if any(wrong):
            ws.close()
            raise RuntimeError(f"the IPC collectives' self-check failed: {wrong}")
    if ex.rank == 0:
        logger.info(
            f"[ipc_comm] decode IPC collectives on {ex.size} ranks: slab {nbytes / 2**20:.2f} MiB per rank, grid "
            f"{(ex.size - 1) * _CHUNKS} x {_THREADS}, all-reduce one-shot below {IPC_TWO_SHOT_ROWS} rows, "
            f"rows <= {max_rows} x {hidden}"
        )
    return ws


def _sum_mode(ws: IpcWorkspace, rows: int, numel: int) -> int:
    """0 one-shot (below ``IPC_TWO_SHOT_ROWS`` rows, when it fits), 1 two-shot."""
    return 0 if rows < IPC_TWO_SHOT_ROWS and numel <= ws.one_cap else 1


class IpcAllreduce(OpWrapper):
    """`(ws, x [rows, width] bf16, pdl=False)` -> bf16 `[rows, width]`: the sum of every tensor-parallel rank's `x`
    on the BF16 wire, `bf16_rn(((x0 + x1) + x2) + x3)` (FP32 adds in rank order, one rounding), the same bits on
    every rank. One-shot below `IPC_TWO_SHOT_ROWS` rows, two-shot (reduce-scatter + all-gather, one destination per
    CTA) from there: both compute the same bits. `pdl`: launch with programmatic stream serialization (the kernel
    waits for its predecessor first thing), honoured where the engine's PDL switch is on. `ws` is `ipc_workspace`'s.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c1 decode: the attention o_b / MoE partial of one row (one-shot)",
            spec=dict(world=4, rows=1, width=5120),
        ),
        Cell(why="c2 decode, one-shot", spec=dict(world=4, rows=2, width=5120)),
        Cell(why="c4 decode, one-shot", spec=dict(world=4, rows=4, width=5120)),
        Cell(why="seven rows: the largest one-shot call", spec=dict(world=4, rows=7, width=5120)),
        Cell(why="c8 decode: the first two-shot row count", spec=dict(world=4, rows=8, width=5120)),
        Cell(why="c16 decode, two-shot", spec=dict(world=4, rows=16, width=5120)),
        Cell(why="c32 decode, two-shot", spec=dict(world=4, rows=32, width=5120)),
        Cell(why="c64 decode, two-shot", spec=dict(world=4, rows=64, width=5120)),
        Cell(
            why="c128 decode: the workspace's largest call (IPC_MAX_ROWS rows)",
            spec=dict(world=4, rows=128, width=5120),
        ),
    )
    note = """
    A collective: every rank of the group issues the same calls in the same stream order (the epochs are per block and
    shared with `ipc_allgather_rows`). The reference needs the other ranks' inputs: the test attaches them as
    `ws.reference_inputs` (rank order). Exact: the FP32 sum of four bf16 values in a fixed order rounds once.
    """

    def __call__(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> torch.Tensor:
        out = torch.empty_like(x)
        native_ops.ipc_sum_bf16(ws.id, x, out, _sum_mode(ws, x.shape[0], x.numel()), pdl, False)
        return out

    def reference(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> torch.Tensor:
        """FP32 adds of the bf16 inputs in rank order, one round to bf16."""
        parts = getattr(ws, "reference_inputs", None) or [x]
        acc = parts[0].float()
        for p in parts[1:]:
            acc = acc + p.float()
        return acc.to(torch.bfloat16)

    def is_valid(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> None:
        assert x.is_cuda and x.dtype == torch.bfloat16, "a bf16 CUDA partial"
        assert x.dim() == 2 and x.is_contiguous() and x.data_ptr() % 16 == 0, (
            "contiguous [rows, width], 16-byte aligned"
        )
        assert 0 < x.shape[0] <= ws.max_rows, "at most the workspace's rows"
        assert x.numel() % (8 * ws.world) == 0, "whole 8-element units in every rank's shard"
        cap = ws.one_cap if _sum_mode(ws, x.shape[0], x.numel()) == 0 else ws.two_cap
        assert x.numel() <= cap, "within the workspace's capacity of that mode"


class IpcAllgatherRows(OpWrapper):
    """`(ws, x [rows, ...], pdl=False)` -> `[world * rows, ...]` of `x`'s dtype: every tensor-parallel rank's `x` in
    rank order along dim 0, bit for bit (what `torch.distributed.all_gather_into_tensor` returns), on the same slabs
    and epochs as `ipc_allreduce`. `ws` is `ipc_workspace`'s."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="c1 split-key indexer: one row's pack (512 positions + 512 fp32 score bits)",
            spec=dict(world=4, rows=1, cols=1024),
        ),
        Cell(why="c4 split-key indexer: four rows' packs", spec=dict(world=4, rows=4, cols=1024)),
        Cell(
            why="c8 split-key indexer: eight rows' packs (the split-key range's edge)",
            spec=dict(world=4, rows=8, cols=1024),
        ),
        Cell(
            why="c9 row-parallel indexer: ceil(9 / 4) = 3 rows of picks a rank",
            spec=dict(world=4, rows=3, cols=512),
        ),
        Cell(
            why="c64 row-parallel indexer: 16 rows of picks a rank",
            spec=dict(world=4, rows=16, cols=512),
        ),
        Cell(
            why="c128 row-parallel indexer: 32 rows of picks a rank",
            spec=dict(world=4, rows=32, cols=512),
        ),
    )
    note = """
    A collective with `ipc_allreduce`'s rules (same workspace, same per-block epochs). The reference needs the other
    ranks' inputs: the test attaches them as `ws.reference_inputs` (rank order). Moves bits: exact.
    """

    def __call__(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> torch.Tensor:
        out = torch.empty((ws.world * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
        native_ops.ipc_all_gather_bytes(ws.id, x, out, pdl, False)
        return out

    def reference(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> torch.Tensor:
        parts = getattr(ws, "reference_inputs", None) or [x]
        return torch.cat(list(parts), dim=0)

    def is_valid(self, ws: IpcWorkspace, x: torch.Tensor, pdl: bool = False) -> None:
        assert x.is_cuda and x.dim() >= 1 and x.is_contiguous(), "a contiguous CUDA tensor"
        assert x.data_ptr() % 16 == 0, "16-byte aligned"
        assert ws.fits_gather(x.numel() * x.element_size()), (
            "whole 16-byte units, every rank's bytes within one parity region"
        )


ipc_allreduce = IpcAllreduce()
ipc_allgather_rows = IpcAllgatherRows()
