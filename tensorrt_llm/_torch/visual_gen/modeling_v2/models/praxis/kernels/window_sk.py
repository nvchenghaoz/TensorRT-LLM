"""Stream-K window attention for the encoder's windows (csrc/window_sk.cu, idea 99).

One persistent launch over every (pass, kv head, 128-row GQA-packed q tile) of one or two windows,
the tiles' 32-key iterations split evenly over P = SMs x CTAs/SM CTAs; split tiles merge their fp32
partials in a fixed piece order (bitwise reproducible). The same math as FlashInfer's FA2 (bf16 in,
fp32 scores / softmax / accumulation, P rounded to bf16 before PV, scale 1/sqrt(D)) in another
order. Built once per machine with load_extension, flags -O3 only (no -use_fast_math: CUDA exp2f,
IEEE division).

The schedule depends only on the layouts (integers) and the device's CTA count: built on the host
once per (layouts, heads) and cached (geometry cache, coach note 1495(B)); no host sync per call.
Workspace (fp32 partial slots and tile counters) per (device, stream): concurrent launches on two
streams never share one; the counters return to zero at the end of every launch.
"""
from __future__ import annotations

import bisect
import functools
import math
import time
from pathlib import Path

import torch
from torch import Tensor

from ..runtime.extension import load_extension

from ..ops.window_layout import WindowLayout

_ROOT = Path(__file__).resolve().parents[1]   # the praxis target
CUDA_FLAGS = ("-O3",)   # no -use_fast_math (coach notes 1202 / 1368): exp2f, div.rn, no FTZ
BQ, BKV, HD, TI = 128, 32, 128, 16
SLOT_FLOATS = 34 * 128 * 4
_EXT = None
_LOG2E = 1.4426950408889634


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_extension("praxis_window_sk", ["csrc/window_sk.cu"], _ROOT, cuda_flags=CUDA_FLAGS)
        print(f"praxis_window_sk: built/loaded with extra_cuda_cflags {list(CUDA_FLAGS)}; "
              f"regs/local/smem/threads {list(_EXT.attrs())}", flush=True)
    return _EXT


@functools.cache
def max_ctas(device_index: int) -> int:
    with torch.cuda.device(device_index):
        return int(ext().max_ctas())


def _segments(layout: WindowLayout):
    from ..ops.window_attention import window_segments
    return window_segments(layout)


Segments = tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]


# Schedule shape (geometry only; any values give the same math per piece, the split points move).
# PIECE_COST: a piece's fixed cost (Q tile load, pipeline ramp, epilogue) in 32-key iterations, added per
# tile to the timeline the CTAs split evenly, so CTAs holding many light tiles get fewer iterations.
# MIN_PIECE: a split leaving a piece of fewer iterations snaps to the tile boundary.
PIECE_COST = [3.0]
MIN_PIECE = [4]
MIN_SHARE = 8
_SCHED_LOG: dict = {}   # every schedule built (read-only device tensors), for the checks' snapshots


def boundaries(n_its: list[int], p: int, piece_cost: float, min_piece: int) -> list[int]:
    """CTA iteration boundaries (strictly increasing, 0 .. T; at most p CTAs) over tiles of ``n_its``
    iterations in order, minimizing the largest CTA load, where a CTA's load is its iterations plus
    piece_cost per piece (tile part) it runs and no piece but a whole tile is shorter than min_piece:
    a greedy fill at capacity L, bisected on L."""
    total = sum(n_its)
    starts, it = [], 0
    for n in n_its:
        starts.append(it)
        it += n

    def fill(cap_l: float):
        bounds, ti, off, cap = [0], 0, 0, cap_l
        while ti < len(n_its):
            rem = n_its[ti] - off
            room = cap - piece_cost
            if rem <= room:                      # the rest of the tile fits
                cap, ti, off = room - rem, ti + 1, 0
                continue
            take = int(math.floor(room)) if room > 0 else 0
            if rem - take < min_piece:
                take = rem - min_piece
            if take >= min_piece:                # a split: both pieces at least min_piece
                off += take
            elif cap == cap_l:                   # a fresh CTA cannot hold it
                return None
            if len(bounds) == p:
                return None
            bounds.append(starts[ti] + off)
            cap = cap_l
        bounds.append(total)
        return bounds

    lo = total / p
    hi = lo + max(n_its) + 2 * piece_cost + min_piece + 1
    best = fill(hi)
    while best is None:
        hi = 2 * hi
        best = fill(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        got = fill(mid)
        if got is None:
            lo = mid
        else:
            hi, best = mid, got
        if hi - lo < 0.25:
            break
    return best


@functools.lru_cache(maxsize=128)
def schedule(passes: tuple[Segments, ...], num_kv_heads: int, group: int, device: torch.device, max_p: int,
             piece_cost: float = 3.0, min_piece: int = 4):
    """(tiles [n, 16] int32, cta_tile [P] int32, cta_start [P + 1] int32, T, P) for one window per pass,
    each given as its query segments ``(q_start, q_end, key ranges)`` (window_attention.window_segments)."""
    t0 = time.perf_counter()
    recs = []
    for pi, segs in enumerate(passes):
        for kvh in range(num_kv_heads):
            for qs, qe, rngs in segs:
                rngs = list(rngs)
                if len(rngs) > 3:
                    raise ValueError(f"segment with {len(rngs)} key ranges")
                keys = sum(b - a for a, b in rngs)
                n_it = -(-keys // BKV)
                flat = []
                for a, b in rngs + [(0, 0)] * (3 - len(rngs)):
                    flat += [a, b - a]
                pend = qe * group
                for p0 in range(qs * group, pend, BQ):
                    recs.append([pi, kvh, p0, pend, *flat, 0, n_it, 0, 0, keys, 0])
    recs.sort(key=lambda r: -r[11])   # heaviest first (stable: pass, head, row order within a weight)
    total = 0
    for r in recs:
        r[10] = total
        total += r[11]
    # small launches (the first call's 40 global tiles) keep whole tiles: never more CTAs than tiles
    # unless each CTA still gets MIN_SHARE iterations
    p = max(1, min(max_p, total, max(len(recs), total // MIN_SHARE)))
    bounds = boundaries([r[11] for r in recs], p, piece_cost, min_piece)
    p = len(bounds) - 1
    starts = bounds[:-1]
    tile_starts = [r[10] for r in recs]
    cta_tile = [bisect.bisect_right(tile_starts, s) - 1 for s in starts]
    for r in recs:
        ts, te = r[10], r[10] + r[11]
        head = bisect.bisect_right(starts, ts) - 1
        last = bisect.bisect_left(starts, te) - 1
        r[12], r[13] = head, last - head + 1
    tiles = torch.tensor(recs, dtype=torch.int32).to(device)
    ctas = torch.tensor(cta_tile, dtype=torch.int32).to(device)
    cstart = torch.tensor(bounds, dtype=torch.int32).to(device)
    _SCHED_LOG[(passes, num_kv_heads, group, str(device), max_p, piece_cost, min_piece)] = (tiles, ctas, cstart)
    split = sum(1 for r in recs if r[13] > 1)
    pieces = [0] * p
    for r in recs:
        for w in range(r[12], r[12] + r[13]):
            pieces[w] += 1
    loads = [bounds[w + 1] - bounds[w] + piece_cost * pieces[w] for w in range(p)]
    print(f"praxis.window_attention: stream-K schedule segments={[len(s) for s in passes]} "
          f"rows={[sum(e - s for s, e, _ in segs) for segs in passes]} tiles={len(recs)} iters={total} P={p} "
          f"split={split} cost={piece_cost} min_piece={min_piece} load max/mean "
          f"{max(loads):.1f}/{sum(loads) / p:.1f} pieces max {max(pieces)} built in "
          f"{1e3 * (time.perf_counter() - t0):.1f} ms", flush=True)
    return tiles, ctas, cstart, total, p


@functools.lru_cache(maxsize=128)
def schedule_concat(subs: tuple[tuple[Segments, int], ...], num_kv_heads: int, group: int, device: torch.device,
                    max_p: int, piece_cost: float = 3.0, min_piece: int = 4):
    """One grid of several launches' schedules (idea 218): ``subs`` ((segments, pass slot), ...) in CTA order,
    each sub-schedule exactly ``schedule(((segments,)), ...)``'s (the same tiles, the same split points and
    piece merges), its tiles' pass index set to the slot, its iteration starts shifted by the iterations, its
    piece heads by the CTAs and its CTA tiles by the tiles before it. No CTA reads another sub-schedule's
    tiles, slots or counters, and no CTA waits on another: every piece computes and merges as in its own
    launch (bitwise). Returns (tiles, cta_tile, cta_start, T, P) as schedule(). Geometry only (cached)."""
    tl, cl, sl = [], [], []
    tot = ctas_n = tiles_n = 0
    for segs, slot in subs:
        tiles, ctas, cstart, total, p = schedule((segs,), num_kv_heads, group, device, max_p, piece_cost, min_piece)
        t, c, s = tiles.cpu().clone(), ctas.cpu(), cstart.cpu()
        if int(t[:, 0].abs().sum()) != 0 or int(s[-1]) != total or s.numel() != p + 1:
            raise ValueError("unexpected single-pass schedule")
        t[:, 0] = slot
        t[:, 10] += tot
        t[:, 12] += ctas_n
        tl.append(t)
        cl.append(c + tiles_n)
        sl.append(s[:-1] + tot)
        tot, ctas_n, tiles_n = tot + total, ctas_n + p, tiles_n + t.shape[0]
    sl.append(torch.tensor([tot], dtype=torch.int32))
    tiles = torch.cat(tl).to(torch.int32).to(device)
    ctas = torch.cat(cl).to(torch.int32).to(device)
    cstart = torch.cat(sl).to(torch.int32).to(device)
    _SCHED_LOG[("concat", subs, num_kv_heads, group, str(device), max_p, piece_cost, min_piece)] = (tiles, ctas, cstart)
    print(f"praxis.window_attention: stream-K one-launch grid slots={[s for _, s in subs]} "
          f"rows={[sum(e - s for s, e, _ in segs) for segs, _ in subs]} tiles={tiles_n} iters={tot} P={ctas_n}",
          flush=True)
    return tiles, ctas, cstart, tot, ctas_n


_WORKSPACE: dict = {}


def _workspace(device: torch.device, p: int, n_tiles: int) -> tuple[Tensor, Tensor]:
    stream = torch.cuda.current_stream(device)
    key = (device.index, stream.cuda_stream)
    ws = _WORKSPACE.get(key)
    if ws is None or ws[0].numel() < 2 * p * SLOT_FLOATS or ws[1].numel() < n_tiles:
        part = torch.empty(2 * p * SLOT_FLOATS, dtype=torch.float32, device=device)
        counters = torch.zeros(max(n_tiles, 4096), dtype=torch.int32, device=device)
        ws = _WORKSPACE[key] = (part, counters)
    return ws


def supported(q: Tensor, k: Tensor, v: Tensor) -> bool:
    """bf16, one sequence, head dim 128, GQA, unit channel stride, 16 B aligned rows, int32 offsets
    (any token / head strides). Metadata only (no values, no host sync)."""
    if not (q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == q.dtype and v.dtype == q.dtype):
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        return False
    if q.shape[3] != HD or k.shape[3] != HD or v.shape[3] != HD or k.shape[1] != v.shape[1]:
        return False
    if q.shape[1] % k.shape[1] or k.shape[2] != v.shape[2]:
        return False
    for t in (q, k, v):
        if t.stride(-1) != 1 or t.stride(1) % 8 or t.stride(2) % 8 or t.data_ptr() % 16:
            return False
        if max(t.stride(1) * t.shape[1], t.stride(2) * t.shape[2]) >= 2 ** 31:
            return False
    return True


def gate_supported(gate: Tensor, q: Tensor) -> bool:
    """Gate logits [1, Nq, Hq] bf16 for q [1, Hq, Nq, D] (any strides, int32 offsets). Metadata only."""
    if not (gate.is_cuda and gate.dtype == torch.bfloat16 and gate.dim() == 3 and gate.device == q.device):
        return False
    if tuple(gate.shape) != (1, q.shape[2], q.shape[1]):
        return False
    return max(abs(gate.stride(1)) * gate.shape[1], abs(gate.stride(2)) * gate.shape[2]) < 2 ** 31


def run_segments(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor], passes: tuple[Segments, ...],
                 outs: list[Tensor], gates: list[Tensor] | None = None) -> None:
    """One launch over 1 or 2 passes: q [1, Hq, Nq, D], k / v [1, Hkv, Nk, D] (any strides, unit channel
    stride), each pass's query rows ``q_start:q_end`` of its segments read the segments' key ranges;
    out [Nq, Hq, D] per pass (rows outside every segment are not written).

    ``gates`` (idea 182): per pass the gate logits [1, Nq, Hq] (gate_supported; rows as q's): each stored
    output row is multiplied by bf16(sigmoid(logit)) per head in the store epilogue, bitwise
    praxis.attn_gate_merge "triton" of the ungated output, so ``out`` [Nq, Hq, D] is the merged
    [Nq, Hq * D] buffer out_proj reads."""
    dev = qs[0].device
    hq, hkv = qs[0].shape[1], ks[0].shape[1]
    tiles, ctas, cstart, total, p = schedule(passes, hkv, hq // hkv, dev, max_ctas(dev.index), PIECE_COST[0],
                                             MIN_PIECE[0])
    part, counters = _workspace(dev, p, tiles.shape[0])
    gs = [] if gates is None else [g[0] for g in gates]
    ext().run([q[0] for q in qs], [k[0] for k in ks], [v[0] for v in vs], [o.transpose(0, 1) for o in outs], gs,
              tiles, ctas, cstart, part, counters, total, p, hq // hkv, HD ** -0.5 * _LOG2E)


def run_concat(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor], outs: list[Tensor],
               gates: list[Tensor] | None, subs: tuple[tuple[Segments, int], ...]) -> None:
    """The launches ``run_segments([qs[slot]], ..., (segments,), [outs[slot]], [gates[slot]])`` of every
    (segments, slot) in ``subs`` as ONE launch (schedule_concat; idea 218): bitwise those launches' outputs.
    qs / ks / vs / outs / gates per pass slot (1 or 2), as run_segments'."""
    dev = qs[0].device
    hq, hkv = qs[0].shape[1], ks[0].shape[1]
    tiles, ctas, cstart, total, p = schedule_concat(subs, hkv, hq // hkv, dev, max_ctas(dev.index), PIECE_COST[0],
                                                    MIN_PIECE[0])
    part, counters = _workspace(dev, p, tiles.shape[0])
    gs = [] if gates is None else [g[0] for g in gates]
    ext().run([q[0] for q in qs], [k[0] for k in ks], [v[0] for v in vs], [o.transpose(0, 1) for o in outs], gs,
              tiles, ctas, cstart, part, counters, total, p, hq // hkv, HD ** -0.5 * _LOG2E)


def gate_test(attn: Tensor, gate: Tensor) -> Tensor:
    """The store epilogue's gate arithmetic alone (stage-0 proof): attn [N, H, D] bf16 contiguous, gate
    logits [N, H] bf16; returns attn * bf16(sigmoid(gate)) [N, H, D] as the SK store computes it."""
    out = torch.empty_like(attn)
    ext().gate_test(attn, gate, out)
    return out


def window_attention_sk(qs: list[Tensor], ks: list[Tensor], vs: list[Tensor],
                        layouts: list[WindowLayout]) -> list[Tensor]:
    """One launch over 1 or 2 windows; returns each pass's [1, Hq, N, D] as a head view of a
    token-major [N, Hq, D] buffer (as window_attention_fa2_encoder)."""
    dev = qs[0].device
    hq = qs[0].shape[1]
    outs = [torch.empty(q.shape[2], hq, HD, dtype=q.dtype, device=dev) for q in qs]
    run_segments(qs, ks, vs, tuple(_segments(lay) for lay in layouts), outs)
    return [o.permute(1, 0, 2)[None] for o in outs]
