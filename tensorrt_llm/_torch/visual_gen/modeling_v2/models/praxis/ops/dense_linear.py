"""The DiT's dense GEMMs as ops: ``praxis.dense_linear`` (reference ``F.linear(x, weight, bias)``) and
``praxis.dense_matmul`` (reference ``x @ weight``, written into ``out`` when given; the shared expert's
packed gate|up and down).

impl "lt_pinned" (PRAXIS_LT_PINNED; idea 115): the same GEMM through cuBLASLt with an algorithm pinned per
served shape (csrc/dense_lt.cu: bf16 operands, CUBLAS_COMPUTE_32F, the bias in cuBLASLt's
BIAS epilogue as torch's addmm does). cuBLAS's own heuristic pick is not the fastest at several served
shapes (experiments/czeo/lt115/stage0.py). The pins are chosen at model warmup (:func:`recording` around
the warmup calls, then :func:`tune`): for each shape the warmup issued (M, N, K, layout, bias), every
cuBLASLt heuristic algorithm (32 MiB workspace) whose output is torch.equal to the reference op on three
seeded input sets with the real weight, timed against the reference alternating; the fastest one is
pinned only when it beats the reference by PIN_MARGIN. Every other shape, any non-contiguous,
misaligned or non-bf16 operand, and PRAXIS_LT_PINNED off run the reference itself. So every output is
bitwise the reference op's; no selection or host sync happens in a served call (a dict lookup on the
host shape). Only fp32 accumulation, no TF32, no reduced-precision mode.
"""
from __future__ import annotations

import contextlib
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..runtime import ops
from ..runtime import settings as praxis_settings

Tensor = torch.Tensor

# PRAXIS_LT_PINNED is declared in __init__.py (off by default; the served profile sets it).
_ROOT = Path(__file__).resolve().parents[1]   # the praxis target
TN, NN = 0, 1
WORKSPACE = 32 << 20
MAX_ALGOS = 16
PIN_MARGIN = 0.01   # pin only an algorithm at least 1% faster than the reference's median
_ALIGN = 256        # cuBLASLt's default operand alignment assumption for heuristic algorithms

_EXT = None
# (layout, M, N, K, has_bias) -> (algo int64[8], workspace bytes) | False (tuned: the reference stays)
_PINS: dict[tuple, tuple[Tensor, int] | bool] = {}
_REC: dict | None = None   # shape -> (weight, bias) recorded while recording()


def ext():
    global _EXT
    if _EXT is None:
        from ..runtime.extension import load_extension
        _EXT = load_extension("praxis_dense_lt", ["csrc/dense_lt.cu"], _ROOT, cuda_flags=("-O3",),
                              ldflags=("-lcublasLt",))
    return _EXT


@ops.op("praxis.dense_linear")
def dense_linear_ref(x: Tensor, weight: Tensor, bias: Tensor | None = None, out: Tensor | None = None) -> Tensor:
    """F.linear(x, weight, bias); with ``out`` (2-D x, no bias) torch.mm(x, weight.t(), out=out), the same GEMM
    written into ``out`` (the action expert's tap_proj into its kv buffer rows)."""
    if out is not None:
        return torch.mm(x, weight.t(), out=out)
    return F.linear(x, weight, bias)


@ops.op("praxis.dense_matmul")
def dense_matmul_ref(x: Tensor, weight: Tensor, out: Tensor | None = None) -> Tensor:
    return x @ weight if out is None else torch.matmul(x, weight, out=out)


def _ok(t: Tensor) -> bool:
    return t.dtype is torch.bfloat16 and t.is_contiguous() and t.data_ptr() % _ALIGN == 0


@ops.implement("praxis.dense_linear", "lt_pinned")
def dense_linear_lt(x: Tensor, weight: Tensor, bias: Tensor | None = None, out: Tensor | None = None) -> Tensor:
    if out is not None:
        # x [M, K] @ weight^T into out [M, N] (contiguous rows): the pin of F.linear's shape (same bits)
        if (not praxis_settings.PRAXIS_LT_PINNED or bias is not None or not x.is_cuda or x.dim() != 2
                or weight.dim() != 2 or out.dim() != 2):
            return dense_linear_ref(x, weight, bias, out)
        M, K = x.shape
        N = weight.shape[0]
        key = (TN, M, N, K, False)
        pin = _PINS.get(key)
        ok = _ok(x) and _ok(weight) and _ok(out) and out.shape == (M, N)
        if not pin or M == 0 or not ok:
            if pin is None and _REC is not None and M > 0 and ok:
                _REC.setdefault(key, (weight, None))
            return dense_linear_ref(x, weight, bias, out)
        ext().matmul(x, weight, None, out, pin[0], TN, pin[1])
        return out
    if not praxis_settings.PRAXIS_LT_PINNED or not x.is_cuda or x.dim() < 2 or weight.dim() != 2:
        return F.linear(x, weight, bias)
    K = x.shape[-1]
    M = x.numel() // K if K else 0
    N = weight.shape[0]
    key = (TN, M, N, K, bias is not None)
    pin = _PINS.get(key)
    if not pin or M == 0:
        if pin is None and _REC is not None and M > 0 and _ok(x) and _ok(weight) \
                and (bias is None or _ok(bias)):
            _REC.setdefault(key, (weight, bias))
        return F.linear(x, weight, bias)
    if not (_ok(x) and _ok(weight) and (bias is None or _ok(bias))):
        return F.linear(x, weight, bias)
    out = x.new_empty(*x.shape[:-1], N)
    ext().matmul(x.view(M, K), weight, bias, out.view(M, N), pin[0], TN, pin[1])
    return out


@ops.implement("praxis.dense_matmul", "lt_pinned")
def dense_matmul_lt(x: Tensor, weight: Tensor, out: Tensor | None = None) -> Tensor:
    if (not praxis_settings.PRAXIS_LT_PINNED or not x.is_cuda or x.dim() != 2 or weight.dim() != 2):
        return dense_matmul_ref(x, weight, out)
    M, K = x.shape
    N = weight.shape[1]
    key = (NN, M, N, K, False)
    pin = _PINS.get(key)
    ok = _ok(x) and _ok(weight) and (out is None or (_ok(out) and out.shape == (M, N)))
    if not pin or M == 0 or not ok:
        if pin is None and _REC is not None and M > 0 and ok:
            _REC.setdefault(key, (weight, None))
        return dense_matmul_ref(x, weight, out)
    if out is None:
        out = x.new_empty(M, N)
    ext().matmul(x, weight, None, out, pin[0], NN, pin[1])
    return out


@contextlib.contextmanager
def recording():
    """Record the shapes the dense ops issue inside the block (with one real weight / bias each) for :func:`tune`."""
    global _REC
    prev = _REC
    _REC = {} if prev is None else prev
    try:
        yield _REC
    finally:
        _REC = prev


def _reference(layout: int, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    return F.linear(x, weight, bias) if layout == TN else x @ weight


def tune(shapes: dict, *, rounds: int = 12, warm: int = 3, max_timed: int | None = None, log=print) -> dict:
    """Pin, per recorded shape, the fastest cuBLASLt algorithm torch.equal to the reference on three seeded
    input sets (the real weight and bias), when it beats the reference by PIN_MARGIN. Host-syncing (warmup
    only). ``max_timed``: time only the first that many exact algorithms in cuBLASLt's heuristic order (all
    when None). Returns {shape: report}."""
    E = ext()
    reports = {}
    t_all = time.perf_counter()
    for key, (weight, bias) in list(shapes.items()):
        if key in _PINS:
            continue
        layout, M, N, K, has_bias = key
        dev = weight.device
        gen = torch.Generator(device=dev)
        xs = []
        for seed in (1, 2, 3):
            gen.manual_seed(1150 + seed)
            xs.append(torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=gen))
        refs = [_reference(layout, x, weight, bias) for x in xs]
        algos, info = E.heuristics(M, N, K, layout, has_bias, K, N, WORKSPACE, MAX_ALGOS)
        out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        exact = []
        for i in range(algos.shape[0]):
            algo, ws = algos[i].clone(), max(int(info[i, 9]), 0)
            try:
                good = True
                for x, ref in zip(xs, refs):
                    E.matmul(x, weight, bias, out, algo, layout, ws)
                    if not torch.equal(out, ref):
                        good = False
                        break
            except RuntimeError:
                good = False
            if good:
                exact.append((i, algo, ws))
        rep = {"heuristic": int(algos.shape[0]), "exact": len(exact)}
        if not exact:
            _PINS[key] = False
            reports[key] = rep
            continue
        if max_timed is not None:
            exact = exact[:max_timed]
        x = xs[0]
        outs = [torch.empty(M, N, device=dev, dtype=torch.bfloat16) for _ in exact]
        arms = [("ref", lambda: _reference(layout, x, weight, bias))]
        for (i, algo, ws), o in zip(exact, outs):
            arms.append((i, lambda algo=algo, ws=ws, o=o: E.matmul(x, weight, bias, o, algo, layout, ws)))
        times = {name: [] for name, _ in arms}
        for r in range(warm + rounds):
            torch.cuda._sleep(1_000_000)
            evs = []
            k = r % len(arms)
            for name, fn in arms[k:] + arms[:k]:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                evs.append((name, s, e))
            torch.cuda.synchronize(dev)
            if r >= warm:
                for name, s, e in evs:
                    times[name].append(s.elapsed_time(e))
        med = {name: statistics.median(t) for name, t in times.items()}
        best = min((name for name in med if name != "ref"), key=lambda n: med[n])
        rep.update(ref_ms=round(med["ref"], 5), best=best, best_ms=round(med[best], 5))
        if med[best] < (1.0 - PIN_MARGIN) * med["ref"]:
            j = [e for e in exact if e[0] == best][0]
            _PINS[key] = (j[1], j[2])
            rep["pinned"] = True
        else:
            _PINS[key] = False
            rep["pinned"] = False
        reports[key] = rep
    n_pin = sum(1 for r in reports.values() if r.get("pinned"))
    if log is not None:
        log(f"praxis.dense_linear lt_pinned: tuned {len(reports)} shapes, pinned {n_pin} "
            f"({time.perf_counter() - t_all:.1f} s)", flush=True)
        for key, rep in reports.items():
            log(f"  {('tn', 'nn')[key[0]]} M={key[1]} N={key[2]} K={key[3]} bias={int(key[4])}: {rep}", flush=True)
    return reports


def pins() -> dict:
    """The current pins (shape -> algorithm config, or None where the reference stays)."""
    E = ext() if _PINS else None
    return {k: (E.config(v[0]) + [v[1]] if v else None) for k, v in _PINS.items()}


def reset() -> None:
    """Forget every pin (tests)."""
    _PINS.clear()
    _ROW_PINS.clear()
    _ROW_LOGGED.clear()
    _ROW_SPAN.clear()
    _CAT_PINS.clear()
    _CAT_REC.clear()


# ---------------------------------------------------------------------------------------------------------
# Row GEMMs at their own row count (idea 176, PRAXIS_ROWS_GEMM_PINNED; needs PRAXIS_LT_PINNED).
#
# The encoder's row cache (step 2: k / v / gate of the span's rows) and its live window (step 1: the gate)
# keep the whole window's bits by running those GEMMs on a [1, M_whole, K] buffer with the rows written in
# at ``offset`` (zeros elsewhere) and narrowing the output: cuBLAS picks another kernel at the rows' own
# count. :func:`rows_linear` runs the GEMM at the rows' own count M_rows with a cuBLASLt algorithm pinned
# per (reference, M_rows, N, K, M_whole, offset) whose output is torch.equal to that padded call narrowed
# to the rows (``ref`` "dense": praxis.dense_linear as served, i.e. with any lt_pinned pin at M_whole;
# "linear": F.linear). The pins are proven at model warmup (:func:`tune_rows`, after :func:`tune`) on three
# seeded input sets with the real weight, the rows at the served offset and at offset 0, and a repeat; only
# algorithms without split-K or with the fp32 (compute-type) split-K reduction. A pin is kept only when it
# beats the padded GEMM itself (without its copy / zero) by PIN_MARGIN. Every other shape (another prompt
# length beyond the tuned span, an operand that is not contiguous / aligned bf16, the settings off) returns
# None and the caller runs main's padded path. No tuning and no host sync in a served call.
# ---------------------------------------------------------------------------------------------------------

ROWS_TEXT_SPAN = 48   # tune_rows also proves every recorded shape shifted by 1..47 more text tokens (prompts)
# (ref, R, N, K, M_whole, off) -> (algo, ws, the lt_pinned entry at M_whole the proof saw) | False
_ROW_PINS: dict[tuple, tuple | bool] = {}
_ROW_REC: dict | None = None   # key -> weight, recorded while recording()
_ROW_LOGGED: set = set()
_ROW_SPAN: dict = {}   # key -> prompt-length variant count of a recorded key (rows_pinned span), else the span arg
_SPLITK_FP32 = 2   # CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE: split-K partials reduced in fp32 (torch's pick)


def row_pin(R: int, weight: Tensor, m_whole: int, offset: int, ref: str, *, span: int | None = None):
    """The :func:`rows_linear` pin ``(algo, workspace)`` for ``R`` rows of ``weight`` at (m_whole, offset), or
    None (host only). While recording, a missing key is recorded for :func:`tune_rows` (``span``: its
    prompt-length variant count, :data:`ROWS_TEXT_SPAN` when None; 1 for a row count that does not follow the
    prompt). A caller running the pin itself (:func:`matmul_pinned`) passes contiguous 256-byte aligned bf16
    operands of these shapes."""
    if not (praxis_settings.PRAXIS_ROWS_GEMM_PINNED and praxis_settings.PRAXIS_LT_PINNED) or weight.dim() != 2 \
            or R <= 0 or m_whole <= R or not _ok(weight):
        return None
    N, K = weight.shape
    key = (ref, int(R), N, K, int(m_whole), int(offset))
    pin = _ROW_PINS.get(key)
    if pin and ref == "dense" and _PINS.get((TN, int(m_whole), N, K, False)) is not pin[2]:
        return None
    if pin is None and _ROW_REC is not None:
        _ROW_REC.setdefault(key, weight)
        if span is not None:
            _ROW_SPAN[key] = int(span)
    return (pin[0], pin[1]) if pin else None


def matmul_pinned(x: Tensor, weight: Tensor, out: Tensor, pin: tuple) -> None:
    """``out [R, N] = x [R, K] @ weight [N, K]^T`` with a :func:`row_pin` pin (no checks: the caller's)."""
    ext().matmul(x, weight, None, out, pin[0], TN, pin[1])


def rows_linear(x: Tensor, weight: Tensor, m_whole: int, offset: int, ref: str) -> Tensor | None:
    """The span rows ``x`` ``[1, R, K]`` times ``weight`` ``[N, K]``^T with the bits of ``ref``'s GEMM on a
    ``[1, m_whole, K]`` buffer holding them at ``offset`` (narrowed back to the rows), or None when no pin
    exists for the shape (the caller runs that padded GEMM). Host-only selection (a dict lookup)."""
    if not (praxis_settings.PRAXIS_ROWS_GEMM_PINNED and praxis_settings.PRAXIS_LT_PINNED) or not x.is_cuda \
            or x.dim() != 3 or x.shape[0] != 1 or weight.dim() != 2:
        return None
    R, K = x.shape[1], x.shape[2]
    N = weight.shape[0]
    if R == 0 or m_whole <= R or not (_ok(x) and _ok(weight)) or weight.shape[1] != K:
        return None
    key = (ref, R, N, K, int(m_whole), int(offset))
    pin = _ROW_PINS.get(key)
    if pin and ref == "dense" and _PINS.get((TN, int(m_whole), N, K, False)) is not pin[2]:
        # the padded GEMM's own lt_pinned state changed since the proof (a later tune): fail closed
        if key not in _ROW_LOGGED:
            _ROW_LOGGED.add(key)
            print(f"praxis rows GEMM: lt_pinned state at M_whole={m_whole} changed since the proof of {key}: "
                  f"main's padded GEMM", flush=True)
        return None
    if not pin:
        if pin is None:
            if _ROW_REC is not None:
                _ROW_REC.setdefault(key, weight)
            elif key not in _ROW_LOGGED:
                _ROW_LOGGED.add(key)
                print(f"praxis rows GEMM: no pin for {key[0]} R={R} N={N} K={K} M_whole={m_whole} "
                      f"offset={offset}: main's padded GEMM", flush=True)
        return None
    out = x.new_empty(1, R, N)
    ext().matmul(x.view(R, K), weight, None, out.view(R, N), pin[0], TN, pin[1])
    return out


@contextlib.contextmanager
def recording_rows():
    """Record the row GEMMs :func:`rows_linear` meets inside the block (one real weight each) for :func:`tune_rows`."""
    global _ROW_REC
    prev = _ROW_REC
    _ROW_REC = {} if prev is None else prev
    try:
        yield _ROW_REC
    finally:
        _ROW_REC = prev


def _padded(ref: str, x: Tensor, weight: Tensor, m_whole: int, offset: int) -> Tensor:
    """Main's path: x's rows in a zero ``[1, m_whole, K]`` buffer at offset, ref's GEMM, narrowed to the rows."""
    R, K = x.shape
    buf = x.new_zeros(1, m_whole, K)
    buf[0, offset:offset + R].copy_(x)
    full = ops.call("praxis.dense_linear", buf, weight) if ref == "dense" else F.linear(buf, weight)
    return full[0, offset:offset + R]


def _variants(key: tuple, span: int) -> list[tuple]:
    """The recorded shape with 0..span-1 more global (text) tokens: a span offset > 0 shifts with M_whole
    (step 2's noised rows after the globals), a span at 0 grows with it (step 1's live window)."""
    ref, R, N, K, Mw, off = key
    if off > 0:
        return [(ref, R, N, K, Mw + d, off + d) for d in range(span)]
    return [(ref, R + d, N, K, Mw + d, 0) for d in range(span)]


def _row_candidates(E, R: int, N: int, K: int, Mw: int) -> list[tuple]:
    """cuBLASLt's heuristic algorithms at R rows, then the M_whole ones rebuilt at R rows (deduplicated by
    config; split-K only with the fp32 reduction)."""
    out, seen = [], set()

    def add(name, algo, ws, cfg):
        cfg = tuple(cfg)
        if cfg in seen or (cfg[3] > 1 and cfg[4] != _SPLITK_FP32):
            return
        seen.add(cfg)
        out.append((name, algo, ws, cfg))

    algos, info = E.heuristics(R, N, K, TN, False, K, N, WORKSPACE, MAX_ALGOS)
    for i in range(algos.shape[0]):
        add(f"rows#{i}", algos[i].clone(), max(int(info[i, 9]), 0), [int(v) for v in info[i, :9]])
    algos_w, info_w = E.heuristics(Mw, N, K, TN, False, K, N, WORKSPACE, MAX_ALGOS)
    for i in range(algos_w.shape[0]):
        cfg = [int(v) for v in info_w[i, :9]]
        if tuple(cfg) in seen:
            continue
        try:
            algo = E.from_config(R, N, K, TN, False, K, N, cfg)
            ws = E.check(R, N, K, TN, False, K, N, algo)
        except RuntimeError:
            continue
        if ws < 0:
            continue
        add(f"whole#{i}", algo, max(int(ws), max(int(info_w[i, 9]), 0)), cfg)
    return out


def tune_rows(shapes: dict, *, span: int = ROWS_TEXT_SPAN, rounds: int = 10, warm: int = 2, max_timed: int = 6,
              log=print) -> dict:
    """Prove and pin, per recorded row GEMM and its prompt-length variants (:func:`_variants`), the fastest
    cuBLASLt algorithm at the rows' own count whose output is torch.equal to main's padded GEMM narrowed to
    the rows. Host-syncing (warmup only; run after :func:`tune`, whose pins the "dense" reference reads).
    Returns {key: report}."""
    E = ext()
    reports = {}
    t_all = time.perf_counter()
    todo = {}
    for key, weight in shapes.items():
        for v in _variants(key, min(_ROW_SPAN.get(key, span), span)):
            todo.setdefault(v, (weight, v == key))
    for key, (weight, recorded) in todo.items():
        if key in _ROW_PINS:
            continue
        ref, R, N, K, Mw, off = key
        dev = weight.device
        gen = torch.Generator(device=dev)
        xs = []
        for seed in (1, 2, 3):
            gen.manual_seed(1760 + seed)
            xs.append(torch.randn(R, K, device=dev, dtype=torch.bfloat16, generator=gen))
        offs = (off, 0) if off else (0, Mw - R)   # the served offset, and another
        refs = [[_padded(ref, x, weight, Mw, o) for o in offs] for x in xs]
        cands = _row_candidates(E, R, N, K, Mw)
        out = torch.empty(R, N, device=dev, dtype=torch.bfloat16)
        exact = []
        for name, algo, ws, cfg in cands:
            good = True
            try:
                for x, rr in zip(xs, refs):
                    E.matmul(x, weight, None, out, algo, TN, ws)
                    if not all(torch.equal(out, r) for r in rr):
                        good = False
                        break
                if good:   # a repeat on the first set: the same bits
                    E.matmul(xs[0], weight, None, out, algo, TN, ws)
                    good = torch.equal(out, refs[0][0])
            except RuntimeError:
                good = False
            if good:
                exact.append((name, algo, ws, cfg))
        rep = {"candidates": len(cands), "exact": len(exact), "recorded": recorded}
        if not exact:
            _ROW_PINS[key] = False
            reports[key] = rep
            continue
        exact = exact[:max_timed]
        x = xs[0]
        buf = x.new_zeros(1, Mw, K)
        buf[0, off:off + R].copy_(x)
        outs = [torch.empty(R, N, device=dev, dtype=torch.bfloat16) for _ in exact]
        if ref == "dense":
            arms = [("padded", lambda: ops.call("praxis.dense_linear", buf, weight))]
        else:
            arms = [("padded", lambda: F.linear(buf, weight))]
        credit = bool(praxis_settings.PRAXIS_ROWS_PIN_COPY_CREDIT)
        if credit:   # idea 227: the caller's copy of the rows into the padded buffer (what a pin also saves)
            arms.append(("copy", lambda: buf[0, off:off + R].copy_(x)))
        for (name, algo, ws, cfg), o in zip(exact, outs):
            arms.append((name, lambda algo=algo, ws=ws, o=o: E.matmul(x, weight, None, o, algo, TN, ws)))
        times = {name: [] for name, _ in arms}
        for r in range(warm + rounds):
            torch.cuda._sleep(200_000)
            evs = []
            k = r % len(arms)
            for name, fn in arms[k:] + arms[:k]:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                evs.append((name, s, e))
            torch.cuda.synchronize(dev)
            if r >= warm:
                for name, s, e in evs:
                    times[name].append(s.elapsed_time(e))
        med = {name: statistics.median(t) for name, t in times.items()}
        best = min((name for name in med if name not in ("padded", "copy")), key=lambda n: med[n])
        j = [e for e in exact if e[0] == best][0]
        rep.update(padded_ms=round(med["padded"], 5), best=best, best_ms=round(med[best], 5), cfg=list(j[3]))
        # idea 227: a third of the copy per key. The copy is made once per block for up to three row GEMMs (k, v,
        # gate), so pins each within copy/3 of the padded GEMM never cost more than the one copy they save.
        copy_ms = med["copy"] if credit else 0.0
        if credit:
            rep["copy_ms"] = round(copy_ms, 5)
        if med[best] < (1.0 - PIN_MARGIN) * med["padded"] + copy_ms / 3.0:
            # (algo, workspace, the padded GEMM's lt_pinned entry the proof ran against: rows_linear checks it)
            _ROW_PINS[key] = (j[1], j[2], _PINS.get((TN, Mw, N, K, False)))
            rep["pinned"] = True
        else:
            _ROW_PINS[key] = False
            rep["pinned"] = False
        reports[key] = rep
    n_pin = sum(1 for r in reports.values() if r.get("pinned"))
    if log is not None:
        log(f"praxis rows GEMM pinned: {len(shapes)} recorded shapes, {len(reports)} tuned with prompt-length "
            f"variants (span {span}), pinned {n_pin}, no exact candidate "
            f"{sum(1 for r in reports.values() if not r['exact'])} ({time.perf_counter() - t_all:.1f} s)", flush=True)
        for key, rep in reports.items():
            if rep["recorded"]:
                log(f"  {key[0]} R={key[1]} N={key[2]} K={key[3]} M_whole={key[4]} offset={key[5]}: {rep}", flush=True)
    return reports


def row_pins() -> dict:
    """The current row pins (key -> algorithm config + workspace, or None where main's padded GEMM stays)."""
    E = ext() if _ROW_PINS else None
    return {k: (E.config(v[0]) + [v[1]] if v else None) for k, v in _ROW_PINS.items()}


# ---------------------------------------------------------------------------------------------------------
# Prompt-length variants of the dense GEMM pins (idea 230, PRAXIS_LT_TEXT_SPAN; needs PRAXIS_LT_PINNED).
#
# The encoder's GEMMs run at the pass's window row count, which holds the prompt's text tokens: a served
# prompt longer than the warmup's issues every such GEMM at an M the warmup never recorded, so it misses
# _PINS and runs the reference (experiments/czeo/ltspan/stage0.py: 86 GEMMs per call, the guided pass's).
# While warmup records, the encoder tower notes each pass's issued window row count (:func:`note_text_window`,
# host-only); :func:`tune_span` (after :func:`tune`, before :func:`tune_rows`, whose "dense" proofs read
# _PINS at M_whole + d) proves, for every recorded key at a noted window M, the shapes with d = 1..span-1 more
# text tokens (M + d: one window per pass, the passes never share a GEMM) by :func:`tune`'s own procedure:
# the fastest cuBLASLt heuristic algorithm torch.equal to the reference on three seeded input sets with the
# real weight at that very (M, N, K), pinned only when it beats the reference by PIN_MARGIN, else False.
# Nothing is shared across M; nothing is tuned in a served call.
# ---------------------------------------------------------------------------------------------------------

_WIN_REC: set | None = None   # the encoder passes' window row counts noted while recording_windows()


def note_text_window(rows: int) -> None:
    """The encoder tower's issued window row count of one pass (host int); kept only while recording."""
    if _WIN_REC is not None:
        _WIN_REC.add(rows)


@contextlib.contextmanager
def recording_windows():
    """Collect the encoder passes' window row counts met inside the block (for :func:`tune_span`)."""
    global _WIN_REC
    prev = _WIN_REC
    _WIN_REC = set() if prev is None else prev
    try:
        yield _WIN_REC
    finally:
        _WIN_REC = prev


def tune_span(shapes: dict, windows, *, span: int = ROWS_TEXT_SPAN, rounds: int = 6, warm: int = 2,
              max_timed: int = 4, log=print) -> dict:
    """Prove and pin the prompt-length variants (M + 1 .. M + span - 1) of every recorded dense key whose M is
    a noted encoder window (see the section note). Host-syncing (warmup only). Returns {key: report}."""
    t_all = time.perf_counter()
    windows = {int(w) for w in windows}
    todo = {}
    base = sorted(k for k in shapes if k[1] in windows)
    for key in base:
        layout, M, N, K, has_bias = key
        for d in range(1, span):
            v = (layout, M + d, N, K, has_bias)
            if v not in _PINS and v not in todo:
                todo[v] = shapes[key]
    reports = tune(todo, rounds=rounds, warm=warm, max_timed=max_timed, log=None)
    if log is not None:
        n_pin = sum(1 for r in reports.values() if r.get("pinned"))
        log(f"praxis.dense_linear lt_pinned text span (idea 230): windows {sorted(windows)}, {len(base)} recorded "
            f"keys at them, {len(reports)} variants (span {span}) tuned, pinned {n_pin}, no exact candidate "
            f"{sum(1 for r in reports.values() if not r['exact'])} ({time.perf_counter() - t_all:.1f} s)",
            flush=True)
    return reports


# ---------------------------------------------------------------------------------------------------------
# The action expert's AdaLN projections as one GEMM (idea 210, PRAXIS_EXPERT_ADALN_BATCHED; needs PRAXIS_LT_PINNED).
#
# Every block's adaln_attn.proj and adaln_mlp.proj (Linear 1024 -> 1024 + bias) runs on the same silu(cond)
# [1, Q, 1024]: 32 latency-bound GEMMs per forward. :func:`adaln_concat` runs them as one GEMM over the
# concatenated weight [nb * block, K] + bias (ActionExpert.derive_adaln) with a cuBLASLt algorithm pinned per
# (M, N, K, block) whose every block's ``block`` columns are torch.equal to that block's own F.linear (cuBLAS's
# per-block kernel config, rebuilt at N; no heuristic algorithm at N is). The pins are proven at model warmup
# (:func:`tune_concat`, after :func:`tune`): the per-block shape's configs (algo 67, every tile, stages 34-36,
# custom options) torch.equal to F.linear on three seeded sets, each rebuilt at N and kept when all nb slices are
# torch.equal to the per-block F.linear on the three sets and a repeat, with the real weights; the fastest is
# pinned only when it beats main's nb F.linear by PIN_MARGIN. Other shapes and the settings off return None (the
# caller runs main's per-block Linear). No tuning and no host sync in a served call.
# ---------------------------------------------------------------------------------------------------------

_CAT_PINS: dict[tuple, tuple | bool] = {}   # (M, N, K, block) -> (algo, ws) | False
_CAT_REC: dict = {}                          # key -> (weight, bias), recorded while recording() is active
CAT_TILES, CAT_STAGES, CAT_CUSTOM = range(0, 800), (34, 35, 36), range(0, 160)
CAT_MAX_TIMED = 16


@ops.op("praxis.expert_adaln_scales")
def expert_adaln_scales_ref(x: Tensor, weight: Tensor, bias: Tensor, block: int) -> Tensor:
    """The per-block projections ``F.linear(x, weight_i, bias_i)`` of the ``weight.shape[0] // block`` row blocks,
    concatenated on the last dim ``[..., nb * block]`` (the action expert's AdaLN scales, block i's columns
    ``[i * block, (i + 1) * block)``)."""
    nb = weight.shape[0] // block
    return torch.cat([F.linear(x, weight[i * block:(i + 1) * block], bias[i * block:(i + 1) * block])
                      for i in range(nb)], dim=-1)


@ops.implement("praxis.expert_adaln_scales", "lt_concat")
def expert_adaln_scales_lt(x: Tensor, weight: Tensor, bias: Tensor, block: int) -> Tensor:
    out = adaln_concat(x, weight, bias, block)
    return expert_adaln_scales_ref(x, weight, bias, block) if out is None else out


def adaln_concat(x: Tensor, weight: Tensor, bias: Tensor, block: int) -> Tensor | None:
    """``expert_adaln_scales`` as one pinned GEMM, or None where no pin exists for the shape (the caller runs the
    per-block GEMMs). Host-only selection (a dict lookup)."""
    if not (praxis_settings.PRAXIS_EXPERT_ADALN_BATCHED and praxis_settings.PRAXIS_LT_PINNED) or not x.is_cuda \
            or x.dim() < 2 or weight.dim() != 2 or bias is None:
        return None
    K = x.shape[-1]
    M = x.numel() // K if K else 0
    N = weight.shape[0]
    if M == 0 or N % block or weight.shape[1] != K or not (_ok(x) and _ok(weight) and _ok(bias)):
        return None
    key = (M, N, K, block)
    pin = _CAT_PINS.get(key)
    if not pin:
        if pin is None and _REC is not None:
            _CAT_REC.setdefault(key, (weight, bias))
        return None
    out = x.new_empty(*x.shape[:-1], N)
    ext().matmul(x.view(M, K), weight, bias, out.view(M, N), pin[0], TN, pin[1])
    return out


def _cat_candidates(E, M: int, N: int, K: int, block: int, w0: Tensor, b0: Tensor, xs: list, refs0: list) -> list:
    """The per-block shape's configs torch.equal to F.linear (block 0's weight) on the three sets, rebuilt at N
    (deduplicated), then cuBLASLt's own heuristic algorithms at N."""
    out = torch.empty(M, block, device=w0.device, dtype=torch.bfloat16)
    cfgs = []
    for tile in CAT_TILES:
        for st in CAT_STAGES:
            for cu in CAT_CUSTOM:
                cfg = [67, tile, st, 1, 0, 0, cu, 0, 0]
                try:
                    a = E.from_config(M, block, K, TN, True, K, block, cfg)
                    ws = E.check(M, block, K, TN, True, K, block, a)
                except RuntimeError:
                    continue
                if ws < 0:
                    continue
                good = True
                try:
                    for x, r in zip(xs, refs0):
                        E.matmul(x, w0, b0, out, a, TN, max(int(ws), 0))
                        if not torch.equal(out, r):
                            good = False
                            break
                except RuntimeError:
                    good = False
                if good:
                    cfgs.append(cfg)
    cands, seen = [], set()
    for cfg in cfgs:
        try:
            a = E.from_config(M, N, K, TN, True, K, N, cfg)
            ws = E.check(M, N, K, TN, True, K, N, a)
        except RuntimeError:
            continue
        if ws >= 0 and tuple(cfg) not in seen:
            seen.add(tuple(cfg))
            cands.append((f"cfg{len(cands)}", a, max(int(ws), 0), cfg))
    algos, info = E.heuristics(M, N, K, TN, True, K, N, WORKSPACE, MAX_ALGOS)
    for i in range(algos.shape[0]):
        cfg = [int(v) for v in info[i, :9]]
        if tuple(cfg) not in seen:
            seen.add(tuple(cfg))
            cands.append((f"h{i}", algos[i].clone(), max(int(info[i, 9]), 0), cfg))
    return cands, len(cfgs)


def tune_concat(*, rounds: int = 12, warm: int = 3, log=print) -> dict:
    """Prove and pin the AdaLN concat GEMM of every shape :func:`adaln_concat` recorded (see the section note).
    Host-syncing (warmup only). Returns {key: report}."""
    E = ext()
    reports = {}
    t_all = time.perf_counter()
    for key, (weight, bias) in list(_CAT_REC.items()):
        if key in _CAT_PINS:
            continue
        M, N, K, block = key
        nb = N // block
        dev = weight.device
        gen = torch.Generator(device=dev)
        xs = []
        for seed in (1, 2, 3):
            gen.manual_seed(2100 + seed)
            xs.append(F.silu(torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=gen)))
        ws_ = [weight[i * block:(i + 1) * block] for i in range(nb)]
        bs_ = [bias[i * block:(i + 1) * block] for i in range(nb)]
        refs = [[F.linear(x, w, b) for w, b in zip(ws_, bs_)] for x in xs]
        cands, n_block = _cat_candidates(E, M, N, K, block, ws_[0], bs_[0], xs, [r[0] for r in refs])
        out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        exact = []
        for name, algo, ws, cfg in cands:
            good = True
            try:
                for x, rr in zip(xs, refs):
                    E.matmul(x, weight, bias, out, algo, TN, ws)
                    if not all(torch.equal(out[:, i * block:(i + 1) * block], rr[i]) for i in range(nb)):
                        good = False
                        break
                if good:   # a repeat on the first set: the same bits
                    E.matmul(xs[0], weight, bias, out, algo, TN, ws)
                    good = all(torch.equal(out[:, i * block:(i + 1) * block], refs[0][i]) for i in range(nb))
            except RuntimeError:
                good = False
            if good:
                exact.append((name, algo, ws, cfg))
        rep = {"block_exact_cfgs": n_block, "candidates": len(cands), "exact": len(exact)}
        if not exact:
            _CAT_PINS[key] = False
            reports[key] = rep
            continue
        x = xs[0]

        def main_blocks(x=x, ws_=ws_, bs_=bs_):
            for w, b in zip(ws_, bs_):
                F.linear(x, w, b)
        timed = exact[:CAT_MAX_TIMED]
        outs = [torch.empty(M, N, device=dev, dtype=torch.bfloat16) for _ in timed]
        arms = [("main", main_blocks)]
        for (name, algo, ws, cfg), o in zip(timed, outs):
            arms.append((name, lambda algo=algo, ws=ws, o=o: E.matmul(x, weight, bias, o, algo, TN, ws)))
        times = {name: [] for name, _ in arms}
        for r in range(warm + rounds):
            torch.cuda._sleep(2_000_000)   # the host queues main's nb launches ahead of the GPU
            evs = []
            k = r % len(arms)
            for name, fn in arms[k:] + arms[:k]:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                evs.append((name, s, e))
            torch.cuda.synchronize(dev)
            if r >= warm:
                for name, s, e in evs:
                    times[name].append(s.elapsed_time(e))
        med = {name: statistics.median(t) for name, t in times.items()}
        best = min((n for n in med if n != "main"), key=lambda n: med[n])
        j = [e for e in timed if e[0] == best][0]
        rep.update(main_ms=round(med["main"], 5), best=best, best_cfg=j[3], best_ms=round(med[best], 5))
        if med[best] < (1.0 - PIN_MARGIN) * med["main"]:
            _CAT_PINS[key] = (j[1], j[2])
            rep["pinned"] = True
        else:
            _CAT_PINS[key] = False
            rep["pinned"] = False
        reports[key] = rep
    if log is not None:
        n_pin = sum(1 for r in reports.values() if r.get("pinned"))
        log(f"praxis expert AdaLN concat: tuned {len(reports)} shapes, pinned {n_pin} "
            f"({time.perf_counter() - t_all:.1f} s)", flush=True)
        for key, rep in reports.items():
            log(f"  M={key[0]} N={key[1]} K={key[2]} block={key[3]}: {rep}", flush=True)
    return reports


def cat_pins() -> dict:
    """The current AdaLN concat pins (key -> algorithm config + workspace, or None where main's per-block stays)."""
    E = ext() if _CAT_PINS else None
    return {k: (E.config(v[0]) + [v[1]] if v else None) for k, v in _CAT_PINS.items()}
