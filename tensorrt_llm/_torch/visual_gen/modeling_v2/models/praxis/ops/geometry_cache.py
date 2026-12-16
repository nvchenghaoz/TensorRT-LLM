# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded caches of per-geometry constants (rotary tables, positions, the expert's masks and ids).

Every tensor these caches hold depends only on the window geometry (plain ints), the device and,
for tables built from a positions tensor, that tensor itself. A positions tensor enters a key as
``tensor_key(t)`` (its identity and version counter) and the entry keeps a reference to it, so the
identity cannot be reused while the entry lives and an in-place write to it misses the cache.
Consumers only read the cached tensors (no op in the recipe writes a table, mask or id in place).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

from torch import Tensor

# Distinct geometries: first / later windows x the guided / unguided text lengths, plus one encoder
# geometry per distinct prompt length (the DROID accuracy items); a bounded LRU keeps memory flat.
MAX_ENTRIES = 32


def tensor_key(t: Tensor) -> tuple:
    """The cache-key part of a tensor input: identity, version counter, shape, dtype, device.

    Inference-mode tensors (the server runs under torch.inference_mode) track no version counter;
    their key is the identity alone, which holds because no consumer writes these tensors in place.
    """
    return (id(t), _version(t), tuple(t.shape), t.dtype, t.device)


def _version(t: Tensor) -> int | None:
    if t.is_inference():
        return None
    return t._version


class GeometryCache:
    """A small LRU from a hashable key to a built value; tensors named in ``refs`` stay alive with it."""

    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[Hashable, tuple[tuple, Any]] = OrderedDict()

    def get(self, key: Hashable, build: Callable[[], Any], refs: tuple = ()) -> Any:
        entry = self._entries.get(key)
        if entry is not None and len(entry[0]) == len(refs) and all(a is b for a, b in zip(entry[0], refs)):
            self._entries.move_to_end(key)
            return entry[1]
        value = build()
        self._entries[key] = (tuple(refs), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return value

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
