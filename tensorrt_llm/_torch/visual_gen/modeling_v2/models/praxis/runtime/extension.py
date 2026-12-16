# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JIT build of the Praxis-1 target's CUDA sources (``csrc/``, ``kernels/csrc/``).

Each extension builds once per machine (torch's extension cache) on its first use and loads from the
cache afterwards. Only the SM120 tuning profile selects the ops that use them, so other GPUs never
build them. The default flags carry no ``-use_fast_math``: no approximate math, flush-to-zero or
approximate division.
"""

from __future__ import annotations

import os
from pathlib import Path

_MODS: dict[str, object] = {}

# The target architecture of the builds; the kernels are written for SM120 ("12.0a").
ARCH_ENV = "PRAXIS_KERNEL_ARCH"


def _arch() -> str:
    arch = os.environ.get(ARCH_ENV)
    if arch:
        return arch
    import torch

    major, minor = torch.cuda.get_device_capability()
    return f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"


def load_extension(
    name: str,
    sources: list[str],
    root: Path,
    cuda_flags: tuple[str, ...] = ("-O3",),
    ldflags: tuple[str, ...] = (),
):
    """Builds (once per machine) and loads the CUDA extension ``name`` from ``sources`` under ``root``."""
    mod = _MODS.get(name)
    if mod is not None:
        return mod
    from torch.utils import cpp_extension

    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = _arch()
    try:
        mod = cpp_extension.load(
            name=name,
            sources=[str(Path(root) / s) for s in sources],
            extra_cflags=["-O3"],
            extra_cuda_cflags=list(cuda_flags),
            extra_ldflags=list(ldflags),
            verbose=False,
        )
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old
    _MODS[name] = mod
    return mod
