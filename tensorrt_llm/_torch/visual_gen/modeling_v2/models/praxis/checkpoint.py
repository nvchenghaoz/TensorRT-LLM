# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 checkpoints: LeRobot policy packages and the reference's native layout.

A LeRobot package has a ``config.json`` with ``"type": "praxis"`` whose ``model_config`` holds the
reference's flat config; the native layout has that flat config (``"model_type": "praxis"``) at the
root. Both keep the DiT weights in ``*.safetensors`` files at the root, sharded or not.
"""

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

PRAXIS_CONFIG_TYPE = "praxis"
PRAXIS_HF_IDS = (
    "runwayml/praxis-1-droid",
    "runwayml/praxis-1-yam",
)
CONFIG_FILE = "config.json"
WEIGHTS_INDEX_FILE = "model.safetensors.index.json"
# Hub allow-list for a package: the config, the weights and their sidecars.
DOWNLOAD_PATTERNS = [CONFIG_FILE, "*.safetensors", WEIGHTS_INDEX_FILE, "SHA256SUMS"]


def praxis_config(config: Any, *, source: str = "config") -> dict[str, Any]:
    """A root config as a LeRobot config: a flat native config is wrapped as its ``model_config``."""
    if not isinstance(config, dict):
        raise ValueError(f"{source} is not a JSON object")
    if config.get("type") == PRAXIS_CONFIG_TYPE:
        if not isinstance(config.get("model_config"), dict):
            raise ValueError(f"{source} has no 'model_config' object")
        return config
    if config.get("model_type") == PRAXIS_CONFIG_TYPE:
        return {"type": PRAXIS_CONFIG_TYPE, "model_config": config}
    raise ValueError(f"{source} is not a Praxis policy config")


def read_praxis_config(checkpoint_dir: str | Path) -> dict[str, Any]:
    """The LeRobot config of a package. A flat native config is wrapped as its ``model_config``."""
    path = Path(checkpoint_dir) / CONFIG_FILE
    return praxis_config(json.loads(path.read_text()), source=str(path))


def weight_files(checkpoint_dir: str | Path) -> list[Path]:
    """The safetensors files of the DiT weights, in shard order."""
    root = Path(checkpoint_dir)
    index = root / WEIGHTS_INDEX_FILE
    if index.is_file():
        weight_map = json.loads(index.read_text()).get("weight_map", {})
        files = sorted({root / name for name in weight_map.values()})
    else:
        files = sorted(root.glob("*.safetensors"))
    missing = [str(f) for f in files if not f.is_file()]
    if not files or missing:
        raise FileNotFoundError(
            f"Praxis-1 weights not found in {root}" + (f": missing {missing}" if missing else "")
        )
    return files


class LazyWeights(Mapping):
    """The DiT weights as a mapping that reads each tensor from its shard when it is accessed.

    The pipeline's loader reads and copies one tensor at a time, so host memory holds one tensor
    rather than the whole 54 GB state dict. ``module.load_state_dict`` does not: it copies the
    mapping into a dict first, reading every tensor.
    """

    def __init__(self, checkpoint_dir: str | Path) -> None:
        from safetensors import safe_open

        self._handles = [
            safe_open(str(p), framework="pt", device="cpu") for p in weight_files(checkpoint_dir)
        ]
        self._shard_of: dict[str, int] = {}
        for index, handle in enumerate(self._handles):
            for key in handle.keys():
                if key in self._shard_of:
                    raise ValueError(
                        f"weight {key!r} appears in more than one shard of {checkpoint_dir}"
                    )
                self._shard_of[key] = index

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._handles[self._shard_of[key]].get_tensor(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._shard_of)

    def __len__(self) -> int:
        return len(self._shard_of)


ROUTED_GATE_UP, ROUTED_DOWN = ".routed.gate_up_weight", ".routed.down_weight"
SERVED_FC1, SERVED_FC2 = ".routed.fc1", ".routed.fc2"


def model_keys(checkpoint_keys: Iterable[str]) -> list[str]:
    """The model's parameter names of the checkpoint's tensors (see :func:`to_model_state`)."""
    names = []
    for key in checkpoint_keys:
        if key.endswith(ROUTED_GATE_UP):
            names.append(key[: -len(ROUTED_GATE_UP)] + SERVED_FC1)
        elif key.endswith(ROUTED_DOWN):
            names.append(key[: -len(ROUTED_DOWN)] + SERVED_FC2)
        else:
            names.append(key)
    return names


def to_model_state(
    weights: Mapping[str, torch.Tensor], device: torch.device | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """The checkpoint's DiT tensors under the model's names, each moved to ``device`` first.

    The routed expert banks (gate|up ``[E, C, 2H]``, down ``[E, H, C]``) come in the served layout
    (``routed.fc1`` ``[E, 2H, C]``, up rows then gate rows; ``routed.fc2`` ``[E, C, H]``; see
    ``ops.moe.pack_banks``); every other tensor as stored. One layer's banks are in flight at a time.
    """
    from .ops.moe import pack_banks

    for key in weights:
        if key.endswith(ROUTED_DOWN):
            if key[: -len(ROUTED_DOWN)] + ROUTED_GATE_UP not in weights:
                raise ValueError(f"{key} has no gate|up bank beside it")
            continue
        value = weights[key].to(device) if device is not None else weights[key]
        if key.endswith(ROUTED_GATE_UP):
            stem = key[: -len(ROUTED_GATE_UP)]
            down = weights[stem + ROUTED_DOWN]
            fc1, fc2 = pack_banks(value, down.to(device) if device is not None else down)
            del value, down
            yield stem + SERVED_FC1, fc1
            yield stem + SERVED_FC2, fc2
        else:
            yield key, value
