# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch kernels: weight tables and speculative routed experts (the DeepSeek-V4.1-Flash-1017 SM120 ModelCore's
``ops/prefetch/l2_prefetch.py``, unchanged but for the docstrings).

Every kernel here only issues ``prefetch.global.L2``: it writes nothing and reads only its own index tables, so every
consumer's output is bitwise unchanged; a later read of the same bytes hits L2 instead of DRAM. No host data at replay
and no allocation per call: CUDA-graph safe once the tables are built and the launch classes compiled, both eagerly.

* :func:`plan` / :func:`build_table` / :func:`prefetch`: a fixed list of device tensors as an int64 ``[n, 4]`` chunk
  table ``(address, bytes per row, rows, row stride)`` in first-use order. A contiguous tensor (or any view: its
  storage span) is cut into 64 KB single-row chunks, a 2-D row-strided view (a K-column slice of a weight) becomes
  chunks of whole rows. A tensor whose bytes an earlier entry already covers (a view of a fused weight) is skipped.
  ``grid`` CTAs walk the chunks with a grid stride, one prefetch per 128-byte line.
* :func:`prefetch_experts`: the P local experts with the most (token, expert) pairs in a previous step's routing
  record ``rec`` (int32 router ids; ids outside ``[e0, e0 + n_local)`` are ignored, so every address stays inside the
  weights; ties go to the lower id), up to four first-stage and two second-stage per-expert tensors, each
  ``[n_local, ...]`` contiguous.
"""

from typing import List, Sequence, Tuple

import torch
import triton
import triton.language as tl

CHUNK = 64 * 1024  # bytes per contiguous chunk
LINE = 128
LANES = CHUNK // LINE  # lines per chunk iteration
CHUNK_C = tl.constexpr(CHUNK)
GRID = 16  # CTAs per launch (measured best at M = 8 and M = 128)


@triton.jit
def _pf_line(a):
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [a],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_chunks"])
def _pf_kernel(tab_ptr, n_chunks, LANES: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    e = tl.arange(0, LANES)
    o_lin = e.to(tl.int64) * 128
    for c in range(pid, n_chunks, nprog):
        addr = tl.load(tab_ptr + 4 * c)
        nb = tl.load(tab_ptr + 4 * c + 1)
        rows = tl.load(tab_ptr + 4 * c + 2)
        if rows == 1:  # contiguous chunk (line-aligned start): lane e -> line e
            a = addr + tl.where(o_lin < nb, o_lin, 0)
        else:  # whole rows of a row-strided view (32-bit lane arithmetic)
            stride = tl.load(tab_ptr + 4 * c + 3)
            # Lines per row, +1 for a misaligned start.
            lpr = ((nb + 2 * 128 - 1) // 128).to(tl.int32)
            r = e // lpr
            o = ((e - r * lpr) * 128).to(tl.int64)
            a_r = addr + r.to(tl.int64) * stride
            a0 = a_r - a_r % 128
            m = (r < rows) & (o < (a_r - a0) + nb)
            a = tl.where(m, a0 + o, addr)
        _pf_line(a)


def _span(t: torch.Tensor) -> Tuple[int, int]:
    """[first byte, end byte) of a view's storage span."""
    es = t.element_size()
    a = t.data_ptr()
    return a, a + (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1) * es


def _covered(lo: int, hi: int, spans: List[Tuple[int, int]]) -> bool:
    """Whether the union of ``spans`` covers [lo, hi)."""
    pos = lo
    for c0, c1 in sorted(spans):
        if c0 > pos:
            break
        pos = max(pos, c1)
        if pos >= hi:
            return True
    return pos >= hi


def _segments(tensors) -> list:
    """[address, bytes per row, rows, row stride] per tensor; adjacent contiguous spans merged, spans
    an earlier tensor covers skipped."""
    segs: list = []
    covered: List[Tuple[int, int]] = []
    for t in tensors:
        if t is None or t.numel() == 0:
            continue
        lo, hi = _span(t)
        if _covered(lo, hi, covered):
            continue
        es = t.element_size()
        if (
            t.dim() == 2
            and t.stride(1) == 1
            and not t.is_contiguous()
            and t.shape[1] * es + 2 * LINE <= CHUNK
        ):
            segs.append([lo, t.shape[1] * es, t.shape[0], t.stride(0) * es])
            continue
        covered.append((lo, hi))  # contiguous spans only: a strided view's gaps are not read
        a0 = lo - lo % LINE
        n = hi - a0
        last = segs[-1] if segs else None
        if last is not None and last[2] == 1 and last[0] + last[1] == a0:
            last[1] += n
        else:
            segs.append([a0, n, 1, 0])
    return segs


def plan(tensors) -> List[Tuple[int, int, int, int]]:
    """The chunk rows ``(address, bytes per row, rows, row stride)`` of :func:`build_table` (host only)."""
    rows = []
    for a, nb, nr, st in _segments(tensors):
        if nr == 1:
            for o in range(0, nb, CHUNK):
                rows.append((a + o, min(CHUNK, nb - o), 1, 0))
        else:
            lpr = (nb + 2 * LINE - 1) // LINE
            per = max(1, LANES // lpr)
            for r in range(0, nr, per):
                rows.append((a + r * st, nb, min(per, nr - r), st))
    return rows


def plan_bytes(rows) -> int:
    """Bytes a plan covers."""
    return sum(nb * nr for _, nb, nr, _ in rows)


def build_table(tensors, device) -> torch.Tensor:
    """Device int64 ``[n, 4]`` chunk table for :func:`prefetch` (one H2D copy: call outside any
    capture). The tensors must stay allocated while the table is used."""
    assert all(t.is_cuda for t in tensors if t is not None and t.numel())
    rows = plan(tensors)
    if not rows:
        return torch.zeros(0, 4, dtype=torch.int64, device=device)
    return torch.tensor(rows, dtype=torch.int64, device=device)


def prefetch(table: torch.Tensor, grid: int = GRID, num_warps: int = 4) -> None:
    """Issue L2 prefetches for every chunk of ``table`` on the current stream."""
    n = table.shape[0]
    if n == 0:
        return
    _pf_kernel[(min(grid, n),)](table, n, LANES=LANES, num_warps=num_warps)


# ---- speculative routed-expert prefetch -------------------------------------------------------------


@triton.jit
def _pf_span(base, nbytes, pid, nprog, o_lin):
    for c in range(pid, (nbytes + CHUNK_C - 1) // CHUNK_C, nprog):
        o = c.to(tl.int64) * CHUNK_C + o_lin
        a = base + tl.where(o < nbytes, o, 0)
        _pf_line(a)


_SPEC_RUNTIME_ARGS = (
    "NP",
    "e0",
    "NL",
    "a0",
    "b0",
    "a1",
    "b1",
    "a2",
    "b2",
    "a3",
    "b3",
    "a4",
    "b4",
    "a5",
    "b5",
)


@triton.jit(do_not_specialize=list(_SPEC_RUNTIME_ARGS))
def _spec_kernel(
    rec_ptr,
    NP,
    e0,
    NL,
    a0,
    b0,
    a1,
    b1,
    a2,
    b2,
    a3,
    b3,
    a4,
    b4,
    a5,
    b5,
    P: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    PB: tl.constexpr,
    NLP: tl.constexpr,
    LANES: tl.constexpr,
):
    """a0..a3 / b0..b3: first-stage per-expert base addresses / bytes (NA used); a4, a5 / b4, b5:
    second-stage (NB used). Experts chosen in-kernel from rec (count, then lower id)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    pp = tl.arange(0, PB)
    m = pp < NP
    loc = tl.load(rec_ptr + pp, mask=m, other=-1) - e0
    key = tl.where(m & (loc >= 0) & (loc < NL), loc, NL).to(tl.int32)
    j = tl.arange(0, NLP)
    cnt = tl.histogram(key, NLP)
    cnt = tl.where(j < NL, cnt, 0)
    # Unique per expert: count, then lower id.
    score = tl.where(cnt > 0, cnt * NLP + (NLP - 1 - j), -1)
    chosen = j < 0
    for _p in tl.static_range(P):
        b = tl.max(score, axis=0)
        hit = (score == b) & (b >= 0)
        chosen = chosen | hit
        score = tl.where(hit, -1, score)
    o_lin = tl.arange(0, LANES).to(tl.int64) * 128
    rem = chosen
    for _p in tl.static_range(P):
        e = tl.min(tl.where(rem, j, NLP), axis=0)
        if e < NL:
            e64 = tl.minimum(e, NL - 1).to(tl.int64)
            if NA > 0:
                _pf_span(a0 + e64 * b0, b0, pid, nprog, o_lin)
            if NA > 1:
                _pf_span(a1 + e64 * b1, b1, pid, nprog, o_lin)
            if NA > 2:
                _pf_span(a2 + e64 * b2, b2, pid, nprog, o_lin)
            if NA > 3:
                _pf_span(a3 + e64 * b3, b3, pid, nprog, o_lin)
        rem = rem & (j != e)
    if NB > 0:
        rem = chosen
        for _p in tl.static_range(P):
            e = tl.min(tl.where(rem, j, NLP), axis=0)
            if e < NL:
                e64 = tl.minimum(e, NL - 1).to(tl.int64)
                _pf_span(a4 + e64 * b4, b4, pid, nprog, o_lin)
                if NB > 1:
                    _pf_span(a5 + e64 * b5, b5, pid, nprog, o_lin)
            rem = rem & (j != e)


def _per_expert(ts: Sequence[torch.Tensor], nl: int) -> list:
    out = []
    for t in ts:
        assert t.is_cuda and t.is_contiguous() and t.shape[0] == nl
        out.append((t.data_ptr(), t[0].numel() * t.element_size()))
    return out


def prefetch_experts(
    rec: torch.Tensor,
    n_pairs: int,
    e0: int,
    first: Sequence[torch.Tensor],
    n_experts: int,
    second: Sequence[torch.Tensor] = (),
    grid: int = GRID,
    num_warps: int = 4,
) -> None:
    """L2-prefetch, on the current stream, the ``n_experts`` local experts with the most pairs in
    ``rec[:n_pairs]`` (int32 router ids): their ``first`` slices, then, if given, their ``second``
    slices. No host data, no allocation."""
    if n_experts <= 0 or n_pairs <= 0 or not first:
        return
    assert 1 <= len(first) <= 4 and len(second) <= 2 and rec.dtype == torch.int32
    nl = first[0].shape[0]
    fa = _per_expert(first, nl)
    sb = _per_expert(second, nl)
    pairs = fa + [(0, 0)] * (4 - len(fa)) + sb + [(0, 0)] * (2 - len(sb))
    flat = [v for pair in pairs for v in pair]  # a0, b0, ..., a3, b3 (first stage), a4, b4, a5, b5
    _spec_kernel[(grid,)](
        rec,
        n_pairs,
        e0,
        nl,
        *flat,
        P=int(n_experts),
        NA=len(first),
        NB=len(second),
        PB=max(triton.next_power_of_2(n_pairs), 128),
        NLP=triton.next_power_of_2(nl + 1),
        LANES=LANES,
        num_warps=num_warps,
    )
