# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 CSA2 attention execution of this ModelCore: the Cake decode in front of the shared helper.

On SM120 the shared CSA2 module runs its selected rows through ``CSA2FlashInfer``: the selections
are staged into BF16 pools (``stage_selected``), then FlashInfer's FA2 prefill kernel attends over
them with a sink epilogue. For generation rows this ModelCore reads the packed CSA2 pools in place
instead, with the Cake DeepSeek-V4.1 mixed-cache sparse-MLA decode (``cake_decode``): no staging,
on-chip dequantization, fp32 split partials. Context rows and anything Cake does not serve keep the
shared helper's staged path on the same prepared inputs.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2FlashInfer

from . import cake_decode

_HEAD_DIM = 512
_SWA_TILE = 128


class Sm120FlashInfer(CSA2FlashInfer):
    """``CSA2FlashInfer`` whose generation rows run the Cake decode."""

    def __init__(self, attention=None) -> None:
        super().__init__(attention)
        self._cake = None
        # Set by the module for one forward: the launch after the Cake decode is the low-M O-A
        # (csa2_lowm_wo_a), which reads the output only after its griddepcontrol.wait, so the
        # split merge may trigger its PDL dependents first.
        self.pdl_consumer = False

    def _forward_selected(self, q, metadata, forward_args):
        if not self._takes_cake(q, metadata, forward_args):
            return super()._forward_selected(q, metadata, forward_args)
        attention = self.attention
        attention._validate_helper_output(q, forward_args)
        # Publishes this layer's rows and runs its indexer: exactly once per call.
        inputs = attention.prepare_sparse_inputs(q, metadata, forward_args)
        count, heads = metadata.num_tokens, attention.num_heads
        query = q.view(count, heads, _HEAD_DIM)
        scale = 1.0 / (attention.q_scaling * math.sqrt(_HEAD_DIM))
        sink = forward_args.attention_sinks
        output = forward_args.output
        out = None if output is None else output.view_as(query)
        if inputs.query_ready is not None:
            inputs.query_ready.wait()
        if cake_decode.supported(
            query, inputs.swa_pool, inputs.swa_indices, inputs.main_pool, inputs.topk_indices
        ):
            if self._cake is None:
                self._cake = cake_decode.CakeDecode()
            if out is None:
                out = torch.empty_like(query)
            with torch.cuda.device(q.device):
                self._cake(
                    query,
                    inputs.swa_pool,
                    inputs.swa_indices,
                    inputs.main_pool,
                    inputs.topk_indices,
                    sink,
                    scale,
                    out,
                    mapping=inputs.main_mapping,
                    pdl_consumer=self.pdl_consumer,
                )
            return output if output is not None else out.flatten(1)
        # The shared helper's staged path on these prepared inputs (its prepare_selected tail).
        metadata.stage_selected(inputs, main_logical=inputs.main_logical_indices)
        kv = metadata.swa_pool
        if metadata.num_sparse_topk > _SWA_TILE:
            kv = torch.cat((kv, metadata.extra_pool), dim=1)
        valid = (
            torch.arange(metadata.num_sparse_topk, device=q.device)[None, :]
            < metadata.prepared_lens[:, None]
        )
        result = self(query, kv, valid, sink, scale, protect=metadata._csa2_graph_reserved)
        result = result.flatten(1)
        if output is not None:
            output.copy_(result)
            return output
        return result

    def _takes_cake(self, q, metadata, forward_args) -> bool:
        return (
            forward_args.attention_input_type == AttentionInputType.generation_only
            and metadata.shared_plan is None
            and self.attention is not None
            and not self.attention.sparse_params.use_packed_sparse_attention
            and q.is_cuda
            and cake_decode.cake_available(q.device.index)
        )
