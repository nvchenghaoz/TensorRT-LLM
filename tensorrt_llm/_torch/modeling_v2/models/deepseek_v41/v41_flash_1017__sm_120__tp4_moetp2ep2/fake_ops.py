# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this ModelCore's native ops (csrc/).

The loader imports this module right after the target is found in the family library, so a fake
for an op the library does not define fails the load.
"""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _router_outputs(x, weight):
    m = x.shape[0]
    return (
        x.new_empty((m, 6), dtype=torch.int32),
        x.new_empty((m, 6), dtype=torch.float32),
        x.new_empty((m, weight.shape[0]), dtype=torch.float32),
    )


@torch.library.register_fake(f"{_NS}::dsv4_fused_router")
def _(x, weight, bias, counter, route_scale):
    return _router_outputs(x, weight)


@torch.library.register_fake(f"{_NS}::dsv4_fused_router_route")
def _(
    x,
    weight,
    bias,
    counter,
    route_scale,
    slot_start,
    num_local,
    offsets,
    token_map,
    token_weights,
    dst_rows,
    scale_dst_rows,
    q_out,
    scale_out,
    zero_buf,
):
    return _router_outputs(x, weight)


@torch.library.register_fake(f"{_NS}::cake_sparse_mla_dsv41_mixed_decode")
def _(
    q,
    kv_cache,
    indices,
    extra_kv_cache,
    extra_indices,
    attn_sink,
    output,
    out_lse,
    mid_out,
    mid_lse,
    decode_body,
    chunks_per_block,
    sm_scale,
    pdl,
    merge_trigger_first,
    body_trigger_entry,
):
    return None
