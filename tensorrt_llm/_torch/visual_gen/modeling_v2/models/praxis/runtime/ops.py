# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named ops of the Praxis-1 target with a plain PyTorch reference and swappable implementations.

Every optimized compute step goes through ``call(name, ...)``. The reference body stays for good
and is the oracle for every faster implementation (tests/unittest/.../praxis/ops). The pipeline
selects the implementations it serves per GPU (``praxis1/pipeline.py``, ``serving_ops``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class Op:
    name: str
    reference: Callable
    impls: dict[str, Callable] = field(default_factory=dict)
    selected: str = "reference"

    def fn(self) -> Callable:
        return self.reference if self.selected == "reference" else self.impls[self.selected]


_OPS: dict[str, Op] = {}


def op(name: str) -> Callable[[Callable], Callable]:
    """Registers `fn` as the reference body of op `name`."""

    def register(fn: Callable) -> Callable:
        if name in _OPS:
            raise ValueError(f"op {name!r} registered twice")
        _OPS[name] = Op(name, fn)
        return fn

    return register


def implement(name: str, impl: str) -> Callable[[Callable], Callable]:
    """Registers an alternative implementation `impl` of op `name`."""

    def register(fn: Callable) -> Callable:
        _OPS[name].impls[impl] = fn
        return fn

    return register


def select(choices: dict[str, str]) -> None:
    """Picks one implementation per op, e.g. from a recipe config."""
    for name, impl in choices.items():
        if impl != "reference" and impl not in _OPS[name].impls:
            raise KeyError(f"op {name!r} has no implementation {impl!r}")
        _OPS[name].selected = impl


def selected(name: str) -> str:
    """The implementation currently selected for op `name` ("reference" or an impl name)."""
    return _OPS[name].selected


def call(name: str, *args, **kwargs):
    return _OPS[name].fn()(*args, **kwargs)


def registered() -> dict[str, Op]:
    return dict(_OPS)


@dataclass(frozen=True)
class Diff:
    max_abs: float
    rel_l2: float
    cosine: float

    def __str__(self) -> str:
        return f"max_abs={self.max_abs:.3e} rel_l2={self.rel_l2:.3e} cos={self.cosine:.6f}"


def compare(out: torch.Tensor, ref: torch.Tensor) -> Diff:
    a, b = out.float().flatten(), ref.float().flatten()
    rel = (a - b).norm() / b.norm().clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0)
    return Diff((a - b).abs().max().item(), rel.item(), cos.item())
