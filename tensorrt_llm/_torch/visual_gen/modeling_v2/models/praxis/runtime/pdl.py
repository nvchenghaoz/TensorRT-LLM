# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Programmatic Dependent Launch (PDL) switch for the Praxis-1 target's own kernels.

``PRAXIS_PDL`` (read once at import; default 1). 1: the kernels that support it launch with the
programmatic-stream-serialization attribute. 0: every launch without it.
``PRAXIS_PDL_OFF``: a comma list of kernel names launched without it even when on.

Kernels launched with PDL: ``csrc/moe_gemm.cu``'s fc2 behind an early fc1 ("moe_fc2"; gated by
``PRAXIS_MOE_FC2_EARLY``). It has no ``griddepcontrol.wait``: fc2's tiles wait on a per-tile ready
counter that fc1 releases after its stores (documented at the kernel). Every other kernel follows
the usual rules: the wait comes before any global read of activations and any global write, in
every CTA, above any early return.
"""

from __future__ import annotations

import os

_ENABLED = os.environ.get("PRAXIS_PDL", "1") != "0"
_OFF = frozenset(s.strip() for s in os.environ.get("PRAXIS_PDL_OFF", "").split(",") if s.strip())


def enabled(kernel: str | None = None) -> bool:
    """Launch the kernel ``kernel`` with PDL (PRAXIS_PDL / PRAXIS_PDL_OFF, read once)."""
    return _ENABLED and (kernel is None or kernel not in _OFF)
