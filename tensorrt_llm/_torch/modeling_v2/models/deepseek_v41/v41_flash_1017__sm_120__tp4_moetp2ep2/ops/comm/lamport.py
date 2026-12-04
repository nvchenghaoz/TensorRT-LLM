# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's one-shot Lamport all-reduce for decode steps of at most ``LAMPORT_MAX_ROWS`` rows.

At 1..8 rows the attention output (o_b_proj's partial) and the MoE output are summed by
``allreduce_fusion_kernel_oneshot_lamport`` (``AllReduceStrategy.ONESHOT``): each rank reads every
peer's BF16 row over P2P and sums them in FP32 in rank order with one rounding, so the result is the
same on every rank. The model's AUTO strategy autotunes to NCCL on a PCIe node, and the IPC combine
(``ipc.py``) serves 9..128 rows. ONESHOT falls back to NCCL inside the op where the group has no
peer access or the message is too large.

``trigger_completion_at_end=False`` is honoured by this kernel: it launches its PDL dependents right
after its own wait, while it still polls its peers.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm.mapping import Mapping

# Rows a decode step may have for its TP all-reduces to take the one-shot Lamport kernel.
LAMPORT_MAX_ROWS = 8
# Rows up to which the attention output's all-reduce also triggers its PDL dependents early, the
# tuned range of the earlier full port (the MoE output's does at every Lamport row count).
ATTN_EARLY_TRIGGER_MAX_ROWS = 4

_ALLREDUCES: Dict[Mapping, AllReduce] = {}


def lamport_rows(rows: int) -> bool:
    """Whether a TP all-reduce of ``rows`` rows takes the one-shot Lamport kernel."""
    return 0 < rows <= LAMPORT_MAX_ROWS


def prepare_lamport_allreduce(mapping: Optional[Mapping]) -> bool:
    """Build the ONESHOT ``AllReduce`` of ``mapping``'s TP group (one per mapping); False without one.

    Its workspace is the TP group's shared all-reduce workspace, which the model's own all-reduces
    allocate at construction too: call it at the same point of model construction on every rank.
    """
    if mapping is None or mapping.tp_size <= 1 or mapping.enable_attention_dp:
        return False
    if mapping.is_multi_node():
        return False
    if mapping not in _ALLREDUCES:
        _ALLREDUCES[mapping] = AllReduce(
            mapping=mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16
        )
    return True


def lamport_allreduce(mapping: Mapping) -> AllReduce:
    """The ONESHOT ``AllReduce`` that :func:`prepare_lamport_allreduce` built for ``mapping``."""
    return _ALLREDUCES[mapping]
