# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefetch stream and the site policy of the decode L2 prefetch.

In a captured decode step at TP > 1, each in-graph all-reduce moves only ``[T, hidden]`` and leaves
DRAM idle for its duration. A dedicated prefetch stream uses those windows: it issues
``prefetch.global.L2`` (``l2_prefetch.py``) for the weights the main stream reads next. The kernels
write nothing, so every output is bitwise unchanged; only L2 hit rates change.

* Active only in captured pure-decode steps at TP > 1 whose T the caller admits (:meth:`begin`);
  eager steps and prefill never prefetch. Grid 16 at every admitted T.
* Site **A** (after layer i's wo_b GEMM, before its all-reduce): layer i's router gate weight + bias
  (+ this rank's shared-expert slice when the decode MoE runs it), then the speculative routed
  experts: the P local experts layer i used most in the previous step (P = 3 at T = 5..8, 6 at
  T = 32, none elsewhere; first-stage weights only).
* Site **M** (after layer i's MoE, before its all-reduce): layer i + 1's attention (and Engram)
  weights in first-use order, and the record of layer i's routing for the next step's site A.
* The prefetch stream joins the capture stream once, at the end of the forward (:meth:`join`);
  nothing on the main stream waits for it before.

Measured per layer (one rank's served linears, both sites, all-reduce window W = 10 / 25 / 40 us):
M = 8 saves 11.9 / 14.3 / 15.1 us, M = 32 saves 8.7 / 10.2 / 11.5 us; at M = 128 a 54.8 MB table saves
11.3 us at W = 75 us. Speculative experts: M = 8, P = 3 saves 5.5 us; M = 32, P = 6 saves 5.7 us.
"""

from typing import Dict, Optional, Sequence

import torch

from . import l2_prefetch as _pf

MAX_TOKENS = 128  # a step of T tokens prefetches iff T <= MAX_TOKENS
SPEC_EXPERTS = ((4, 0), (8, 3), (31, 0), (32, 6))  # (bound on T, P experts) ascending; P = 0: none


def spec_experts(num_tokens: int) -> int:
    """Speculative routed experts per layer at ``num_tokens`` rows."""
    for bound, p in SPEC_EXPERTS:
        if num_tokens <= bound:
            return p
    return 0


class L2PrefetchSites:
    """One per model and device. Build eagerly (:meth:`build`, after the weights load and before any
    capture), then per forward: :meth:`begin` once, :meth:`site_a` / :meth:`note_routing` /
    :meth:`site_m` per layer, :meth:`join` at the end. Every per-forward method is a no-op when the
    forward is not active."""

    def __init__(self, device, top_k: int, max_tokens: int = MAX_TOKENS):
        self.device = torch.device(device)
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.stream: Optional[torch.cuda.Stream] = None
        self.tables: Dict[int, Dict[str, torch.Tensor]] = {}
        self.experts: Dict[int, Sequence[torch.Tensor]] = {}
        self.rec: Optional[torch.Tensor] = None  # [n_layers, max_tokens * top_k] int32, -1: none
        self.active = False
        self.p_experts = 0
        self._pending_ids: Dict[int, torch.Tensor] = {}
        self.forks = 0  # host counter of side-stream launches (tests read it around a capture)

    # ---- eager setup -------------------------------------------------------------------------------
    def build(
        self,
        attn: Dict[int, Sequence[torch.Tensor]],
        gate: Dict[int, Sequence[torch.Tensor]],
        gate_shared: Optional[Dict[int, Sequence[torch.Tensor]]] = None,
        experts: Optional[Dict[int, Sequence[torch.Tensor]]] = None,
        n_layers: Optional[int] = None,
    ) -> Dict[str, int]:
        """Tables per layer (tensors in first-use order): ``attn[j]`` = what layer j's decode attention
        (and Engram) reads, ``gate[i]`` = router weight (+ bias), ``gate_shared[i]`` = the gate plus
        this rank's shared-expert slice, ``experts[i]`` = the first-stage per-expert tensors of site
        A's speculative prefetch. Eager only (H2D copies, JIT). Returns the bytes per table kind."""
        assert not torch.cuda.is_current_stream_capturing()
        self.tables = {}
        totals: Dict[str, int] = {}
        for kind, per_layer in (("attn", attn), ("gate", gate), ("gate_sl", gate_shared or {})):
            for i, tensors in per_layer.items():
                if not tensors:
                    continue
                tensors = list(tensors)
                totals[kind] = totals.get(kind, 0) + _pf.plan_bytes(_pf.plan(tensors))
                self.tables.setdefault(i, {})[kind] = _pf.build_table(tensors, self.device)
        self.experts = dict(experts or {})
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        layers = set(self.tables) | set(self.experts)
        n = n_layers if n_layers is not None else (max(layers) + 1 if layers else 0)
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):  # compile every launch class before any capture
            for d in self.tables.values():
                for tab in d.values():
                    _pf.prefetch(tab)
            self.rec = None
            if self.experts and any(p for _, p in SPEC_EXPERTS):
                self.rec = torch.full(
                    (n, self.max_tokens * self.top_k), -1, dtype=torch.int32, device=self.device
                )
                first = next(iter(self.experts))
                for t in range(1, max(b for b, _ in SPEC_EXPERTS) + 1):
                    p = spec_experts(t)
                    if p:
                        _pf.prefetch_experts(
                            self.rec[first], t * self.top_k, 0, self.experts[first], p
                        )
        cur.wait_stream(self.stream)
        return totals

    # ---- per forward ---------------------------------------------------------------------------------
    def begin(self, num_tokens: int, admitted: bool) -> bool:
        """Decide once per forward (host only): active iff ``admitted`` (the caller's captured
        pure-decode check), this stream is capturing, and ``num_tokens`` <= ``max_tokens``."""
        self._pending_ids.clear()
        self.active = bool(
            admitted
            and 0 < num_tokens <= self.max_tokens
            and self.stream is not None
            and self.tables
            and torch.cuda.is_current_stream_capturing()
        )
        self.p_experts = spec_experts(num_tokens) if self.active and self.rec is not None else 0
        if self.p_experts and num_tokens * self.top_k > self.rec.shape[1]:
            self.p_experts = 0
        return self.active

    def _fork(self, fn) -> None:
        self.forks += 1
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            fn()

    def site_a(self, layer: int, num_tokens: int, e0: int = 0, shared_slice: bool = False) -> None:
        """After layer ``layer``'s wo_b GEMM, before its all-reduce: the gate (+ shared slice), then
        the speculative experts from the previous step's record of this layer."""
        if not self.active:
            return
        d = self.tables.get(layer, {})
        tab = d.get("gate_sl") if shared_slice and "gate_sl" in d else d.get("gate")
        if tab is not None:
            self._fork(lambda: _pf.prefetch(tab))
        if self.p_experts and layer in self.experts:
            rec_row, first, p = self.rec[layer], self.experts[layer], self.p_experts
            n = num_tokens * self.top_k
            self._fork(lambda: _pf.prefetch_experts(rec_row, n, e0, first, p))

    def note_routing(self, layer: int, ids: torch.Tensor) -> None:
        """The MoE's router ids of this layer (``[T, top_k]``), for :meth:`site_m` to record."""
        if self.active and self.p_experts:
            self._pending_ids[layer] = ids

    def site_m(self, layer: int) -> None:
        """After layer ``layer``'s MoE, before its all-reduce: layer + 1's attention table, and the
        routing record of ``layer`` (copied on the prefetch stream, read by the next step's site A)."""
        if not self.active:
            return
        tab = self.tables.get(layer + 1, {}).get("attn")
        if tab is not None:
            self._fork(lambda: _pf.prefetch(tab))
        ids = self._pending_ids.pop(layer, None)
        if ids is not None and self.rec is not None and ids.numel() <= self.rec.shape[1]:
            row = self.rec[layer, : ids.numel()]
            self._fork(lambda: row.copy_(ids.reshape(-1)))
            ids.record_stream(self.stream)

    def join(self) -> None:
        """The capture stream waits for the prefetch stream (once per forward, at its end)."""
        if self.active and self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        self.active = False
        self._pending_ids.clear()
