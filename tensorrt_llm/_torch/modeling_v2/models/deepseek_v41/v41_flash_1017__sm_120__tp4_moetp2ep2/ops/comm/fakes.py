# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the IPC collective data ops (csrc/ipcCommOp.cpp).

The ModelCore's ``fake_ops.py`` imports this module; the loader fails a fake whose op the library does not
define. The setup ops
(``ipc_comm_*``) take no CUDA tensors and are never traced, so they have no fakes. Every data op writes its
``out`` argument and returns nothing.
"""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


@torch.library.register_fake(f"{_NS}::ipc_all_reduce_f32")
def _(id, x, out, mode, pdl=False, trigger_early=False):
    return None


@torch.library.register_fake(f"{_NS}::ipc_sum_bf16")
def _(id, x, add, out, mode, pdl=False, trigger_early=False):
    return None


@torch.library.register_fake(f"{_NS}::ipc_all_gather_bytes")
def _(id, x, out, pdl=False, trigger_early=False):
    return None


@torch.library.register_fake(f"{_NS}::ipc_sum_bf16_pr")
def _(id, c, pos, ktop, pre, out, mode, pdl=False, trigger_early=False):
    return None
