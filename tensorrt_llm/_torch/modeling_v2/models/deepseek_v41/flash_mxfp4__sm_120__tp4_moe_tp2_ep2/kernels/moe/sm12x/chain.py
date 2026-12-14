# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the SM12x decode chain shared by its two entries (route from given ids, or route in the router's
launch): the one zero-filled q1 / sf1 / out buffer, the per-row-count route workspaces and the fused fc1 + fc2
launch, on TensorRT-LLM's expert storage (the layout ``moe_weights.load_routed_experts`` fills) read in place."""

from __future__ import annotations

import torch
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc1_act_q1 as _fi_fc1
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_q0_route_triton as _fi_route

from . import fc12_fused, split_k

# The chain's decode sizes (FlashInfer keeps its 8 / 32-row GEMM tiles: at most 128 x 6 / 192 pairs per local expert).
MAX_ROWS = 128


def _align(n: int, a: int = 256) -> int:
    return (n + a - 1) // a * a


def out_buffers(m: int, top_k: int, num_experts: int, inter: int, hidden: int, device):
    """(buf, q1, sf1, out): one uint8 buffer holding the fc1 output codes q1 [m * top_k, I] (E4M3), their scale
    words sf1 and the BF16 output [m, H]. The route launch zero-fills all of it: fc2 reads q1 rows fc1 leaves
    unwritten and scatter-adds into out."""
    pairs = m * top_k
    sf1_shape = _fi_fc1.out_sf_shape(pairs, inter, num_experts)
    n_q1 = pairs * inter
    n_sf1 = sf1_shape[0] * sf1_shape[1] * 4
    off_sf1 = _align(n_q1)
    off_out = _align(off_sf1 + n_sf1)
    buf = torch.empty(off_out + m * hidden * 2, dtype=torch.uint8, device=device)
    q1 = buf[:n_q1].view(torch.float8_e4m3fn).view(pairs, inter)
    sf1 = buf[off_sf1 : off_sf1 + n_sf1].view(torch.int32).view(sf1_shape)
    out = buf[off_out:].view(torch.bfloat16).view(m, hidden)
    return buf, q1, sf1, out


def make_workspaces(num_experts: int, hidden: int, top_k: int, device) -> dict:
    """The chain's load-time state, shared by every layer (one stream orders their launches): the route workspace of
    each row count 1..MAX_ROWS (``route``, FlashInfer's Mxfp8Q0RouteWorkspace; all of them views of one buffer pair
    sized for MAX_ROWS, since one launch uses one at a time), the fused kernel's control words (``sync``) and its fc1
    split-K scratch and counters (``split_scratch`` / ``split_counters``)."""
    n13, n2 = _fi_route.mxfp8_q0_route_workspace_shapes(MAX_ROWS, hidden, top_k, num_experts)
    # 2-byte units, as the shapes count them
    buf13 = torch.empty(n13, dtype=torch.uint16, device=device)
    buf2 = torch.empty(n2, dtype=torch.int16, device=device)
    route = {}
    for m in range(1, MAX_ROWS + 1):
        x = torch.empty(m, hidden, dtype=torch.bfloat16, device=device)
        ids = torch.empty(m, top_k, dtype=torch.int32, device=device)
        route[m] = _fi_route.make_mxfp8_q0_route_workspace(x, ids, num_experts, buf13, buf2)
    grid_x = torch.cuda.get_device_properties(device).multi_processor_count
    scratch, counters = split_k.make_workspace(device, grid_x)
    return dict(
        route=route,
        sync=fc12_fused.make_sync_workspace(device),
        split_scratch=scratch,
        split_counters=counters,
    )


def expert_views(w31: torch.Tensor, w2: torch.Tensor):
    """TensorRT-LLM's int64-packed expert storage as the kernels' uint8 operands (views): w31 [E, 2I, H/16] ->
    [E, 2I, H/2], w2 [E, H, I/16] -> [E, H, I/2]."""
    e, n1, k1 = w31.shape
    _, n2, k2 = w2.shape
    return w31.view(torch.uint8).view(e, n1, k1 * 8), w2.view(torch.uint8).view(e, n2, k2 * 8)


def run_fc12(
    route,
    w31,
    w31_sf,
    w2,
    w2_sf,
    m,
    q1,
    sf1,
    out,
    swiglu_limit,
    sync,
    split_scratch,
    split_counters,
):
    """The fused fc1 + fc2 launch on a routed workspace's tensors (offsets, token_map, token_weights, q_out,
    scale_out)."""
    offsets, token_map, token_weights, a_q, a_sf = route
    w1u, w2u = expert_views(w31, w2)
    fc12_fused.cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4(
        a_q, a_sf, w1u, w31_sf, offsets, w2u, w2_sf, token_map, token_weights, m,
        out_q=q1, out_sf=sf1, out=out, swiglu_limit=swiglu_limit, sync=sync, split_scratch=split_scratch,
        split_counters=split_counters,
    )  # fmt: skip
    return out
