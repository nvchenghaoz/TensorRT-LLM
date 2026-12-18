# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-resetting int32 arrival counters of the folded split-K GEMMs (``splitk``, ``wo_a_splitk``, ``bf16_splitk``),
CUDA-graph safe.

Protocol (every user follows it):
  * a kernel gets ``n`` int32 counters that are 0 between calls;
  * each CTA of a group, after ALL its global stores, runs a block barrier and ONE
    ``atomic_add(+1, sem="acq_rel", scope="gpu")`` on its group's counter; the CTA that sees
    ``old == group_size - 1`` is the last arriver: it reads the others' data (``.cg`` loads),
    finishes, and stores 0 back. No CTA ever spins, so any launch order / residency completes;
  * so a region is 0 after every launch and at every graph replay: no memset node.

Pool: one zeroed ``[_SLOTS, ROW_COUNTERS]`` int32 tensor per GPU, made (and synchronized, so every stream sees the
zeros) by the first :func:`counters` call on that GPU. That call is eager: the engine runs every decode batch size
eagerly (its warmup) before it captures graphs, and the creation asserts that no capture is running.
Rows are handed out per key ``(GPU, capturing, current stream)``: calls on one stream are stream-ordered and share
their row (a folded kernel touches its counters only after its PDL wait, or launches without PDL); two streams never
share one; a captured graph bakes a row that no eager call uses. A row is a view of the pool, so handing one out
during a capture allocates nothing.

Caveat: two graphs that share a capture stream share rows, which is safe only because graph
replays on one stream never overlap (true for TensorRT-LLM's CUDA-graph runner).
"""

import torch

_SLOTS = 256
ROW_COUNTERS = 2048  # counters in one row: the most tiles one folded launch may count

_POOL: dict = {}  # GPU index -> [_SLOTS, ROW_COUNTERS] int32
_ROWS: dict = {}  # key -> row
_USED: dict = {}  # GPU index -> rows handed out


def _pool(idx: int) -> torch.Tensor:
    """The GPU's pool, made on its first (eager) use."""
    pool = _POOL.get(idx)
    if pool is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "the split-K counters are made on their first (eager) call, before any CUDA graph capture"
        )
        pool = torch.zeros(
            (_SLOTS, ROW_COUNTERS), device=torch.device("cuda", idx), dtype=torch.int32
        )
        torch.cuda.synchronize(idx)  # once per GPU: the zeros are visible to every stream
        _POOL[idx] = pool
    return pool


def counters(device, n: int) -> torch.Tensor:
    """``n`` (at most ROW_COUNTERS) zeroed int32 counters for the current stream: its row of the GPU's pool."""
    assert n <= ROW_COUNTERS, f"a folded launch counts at most {ROW_COUNTERS} tiles, got {n}"
    device = torch.device(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        idx,
        torch.cuda.is_current_stream_capturing(),
        torch.cuda.current_stream(idx).cuda_stream,
    )
    row = _ROWS.get(key)
    if row is None:
        pool = _pool(idx)
        used = _USED.get(idx, 0)
        assert used < _SLOTS, f"more than {_SLOTS} streams took split-K counter rows on GPU {idx}"
        row = _ROWS[key] = pool[used]
        _USED[idx] = used + 1
    return row
