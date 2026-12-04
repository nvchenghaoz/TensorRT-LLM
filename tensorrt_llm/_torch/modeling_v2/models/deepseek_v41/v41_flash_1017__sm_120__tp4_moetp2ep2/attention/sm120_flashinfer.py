# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 CSA2 attention execution of this ModelCore: the Cake decode in front of the shared helper.

On SM120 the shared CSA2 module runs its selected rows through ``CSA2FlashInfer``: the selections
are staged into BF16 pools (``stage_selected``), then FlashInfer's FA2 prefill kernel attends over
them with a sink epilogue. For generation rows this ModelCore reads the packed CSA2 pools in place
instead, with the Cake DeepSeek-V4.1 mixed-cache sparse-MLA decode (``cake_decode``): no staging,
on-chip dequantization, fp32 split partials. Context rows and anything Cake does not serve keep the
shared helper's staged path on the same prepared inputs.

The Cake int32 index prep runs once per layer group of a forward instead of once per layer: the
forward's first Cake call also converts every SWA layer's slots (one launch), and the layers of one
staging group (same KV owner and index source) share one main-slot prep (``_CakeShare``).
"""

from __future__ import annotations

import math
import weakref

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2FlashInfer

from . import cake_decode

_HEAD_DIM = 512
_SWA_TILE = 128
# Decode steps of at most this many tokens share one Cake index prep per layer group (the first
# Cake call converts every SWA layer's slots into one int32 [layers, tokens, window] slab); larger
# steps prepare per layer. Measured c1..c8 faster, c16/c32 slower with sharing at 64.
_SWA_SHARE_MAX_TOKENS = 8


def _signature(tensor: torch.Tensor) -> tuple:
    return (tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype)


class _CakeShare:
    """The Cake index preps one forward already launched, kept on the request metadata.

    A frame is one (metadata, cache manager, staging epoch, capture state, SWA refresh): every
    prepare and model forward advances the staging epoch (``reset_routing``), and every SWA
    refresh publishes a new ``csa2_swa_indices`` dict (a decoder replay that raises the SWA read
    floors refreshes mid-forward), so nothing is shared across any of them. The frame keeps the
    dict referenced, so its identity cannot be recycled while the frame lives.
    """

    _ATTR = "_csa2_cake_share"
    # (id(manager), layers, device) -> (manager weakref, int64 device capacities, host tuple).
    _CAPACITIES: dict[tuple, tuple] = {}

    def __init__(self, frame, slabs) -> None:
        self.frame = frame
        self.slabs = slabs
        self.registry: dict = {}  # main_share registry (cake_decode.CakeDecode)
        self.swa_plan = None  # None: not planned yet; False: no layered SWA prep this frame
        self.swa_launched = False

    @classmethod
    def of(cls, source) -> "_CakeShare | None":
        epoch = getattr(source, "_csa2_stage_epoch", None)
        slabs = getattr(source, "csa2_swa_indices", None)
        if epoch is None or not slabs:
            return None
        frame = (
            id(source),
            id(source.kv_cache_manager),
            epoch,
            torch.cuda.is_current_stream_capturing(),
        )
        share = source.__dict__.get(cls._ATTR)
        if share is None or share.frame != frame or share.slabs is not slabs:
            share = cls(frame, slabs)
            source.__dict__[cls._ATTR] = share
        return share

    @classmethod
    def _capacities(cls, manager, layers: int, device):
        """Each SWA layer's pool rows, as ``(int64 device [layers], host tuple)``, or ``None``."""
        key = (id(manager), layers, device)
        cached = cls._CAPACITIES.get(key)
        if cached is not None and cached[0]() is manager:
            return cached[1], cached[2]
        if torch.cuda.is_current_stream_capturing():
            return None
        host = tuple(int(manager.get_swa_buffer(layer).shape[0]) for layer in range(layers))
        table = torch.tensor(host, dtype=torch.int64).to(device)
        cls._CAPACITIES[key] = (weakref.ref(manager), table, host)
        return table, host

    def _plan_swa(self, source, start: int, count: int):
        """The refresh slab of every SWA layer as one ``[layers, count, window]`` view, its int32
        destination and pool rows, or ``False`` when the per-layer slabs are not one buffer."""
        from . import cake_decode

        first = self.slabs.get(0)
        if (
            first is None
            or first.dim() != 2
            or first.dtype != torch.int64
            or not first.is_cuda
            or count > _SWA_SHARE_MAX_TOKENS
        ):
            return False
        tokens, window = first.shape
        if first.stride() != (window, 1) or start + count > tokens:
            return False
        offset, base, size = first.storage_offset(), first.data_ptr(), tokens * window
        # Layers whose rows follow layer 0's in the same allocation (a missing-slot layer's
        # expanded view does not): the refresh slab's SWA layers.
        bound = first.untyped_storage().nbytes() // first.element_size() - offset
        layers = 0
        while (layers + 1) * size <= bound:
            view = self.slabs.get(layers)
            if (
                view is None
                or view.dtype != first.dtype
                or view.shape != first.shape
                or view.stride() != first.stride()
                or view.data_ptr() != base + layers * size * first.element_size()
            ):
                break
            layers += 1
        if layers == 0:
            return False
        try:
            capacities = self._capacities(source.kv_cache_manager, layers, first.device)
        except Exception:  # noqa: BLE001 - a layer without an SWA pool: prepare per layer
            return False
        slab = cake_decode.shared_swa_slots(layers, count, window, first.device)
        if capacities is None or slab is None:
            return False
        slots = first.as_strided(
            (layers, count, window), (tokens * window, window, 1), offset + start * window
        )
        return {
            "start": start,
            "count": count,
            "base": first.data_ptr(),
            "tokens": tokens,
            "window": window,
            "layers": layers,
            "slots": slots,
            "capacity": capacities[0],
            "host_capacity": capacities[1],
            "slab": slab,
        }

    def swa(self, source, layer: int, start: int, count: int, swa_slots, swa_pool):
        """``(swa_ready, swa_layers)`` for this layer's Cake call (``CakeDecode``)."""
        if self.swa_plan is None:
            self.swa_plan = self._plan_swa(source, start, count)
        plan = self.swa_plan
        if (
            not plan
            or plan["start"] != start
            or plan["count"] != count
            or layer >= plan["layers"]
            or plan["host_capacity"][layer] != swa_pool.shape[0]
            or swa_slots.dtype != torch.int64
            or tuple(swa_slots.shape) != (count, plan["window"])
            or swa_slots.stride() != (plan["window"], 1)
            or swa_slots.data_ptr()
            != plan["base"] + (layer * plan["tokens"] + start) * plan["window"] * 8
        ):
            return None, None
        if self.swa_launched:
            return plan["slab"][layer], None
        self.swa_launched = True  # the caller's prep launch converts every layer
        return None, (plan["slots"], plan["capacity"], plan["slab"], layer)

    def main(self, source, layer: int, group, count: int, inputs):
        """``main_share`` for this layer's Cake call, or ``None``."""
        mapping = inputs.main_mapping
        if (
            mapping is None
            or inputs.topk_indices is None
            or inputs.main_pool is None
            or group[0] is None
        ):
            return None
        table, page_size, max_positions, requests, visible = mapping
        start = int(group[2])
        lengths = getattr(source, "csa2_visible_lengths", {}).get(layer)
        # The SWA refresh writes visible[layer] = (position + 1) // ratio[layer], and every layer
        # of one KV owner has the owner's compression ratio (CSA2Layout), so the owner names the
        # visible lengths when they are this layer's refresh row.
        if (
            lengths is None
            or lengths.dim() != 1
            or start + count > lengths.shape[0]
            or tuple(visible.shape) != (count,)
            or visible.dtype != lengths.dtype
            or visible.data_ptr()
            != lengths.data_ptr() + start * lengths.stride(0) * lengths.element_size()
        ):
            return None
        topk = inputs.topk_indices
        key = (
            group[0],  # KV owner
            group[1],  # index source
            start,
            count,
            _signature(topk),
            _signature(table),
            int(page_size),
            int(max_positions),
            _signature(requests),
            _signature(inputs.main_pool),
        )
        return self.registry, key, (topk, table, requests, inputs.main_pool)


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
            swa_ready, swa_layers, main_share = self._cake_shared_indices(inputs, count)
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
                    swa_ready=swa_ready,
                    swa_layers=swa_layers,
                    main_share=main_share,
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

    def _cake_shared_indices(self, inputs, count):
        """``(swa_ready, swa_layers, main_share)``: what this layer's Cake index prep shares with
        the other layers of the forward (``CakeDecode``); ``None`` each when nothing is shared."""
        state = inputs.state
        source = None if state is None else getattr(state, "metadata", None)
        layer = getattr(self.attention, "layer_idx", None)
        group = inputs.stage_group
        if (
            source is None
            or layer is None
            or group is None
            or inputs.swa_indices is None
            or count > _SWA_SHARE_MAX_TOKENS
        ):
            return None, None, None
        share = _CakeShare.of(source)
        if share is None:
            return None, None, None
        start = int(group[2])
        swa_ready, swa_layers = share.swa(
            source, layer, start, count, inputs.swa_indices, inputs.swa_pool
        )
        return swa_ready, swa_layers, share.main(source, layer, group, count, inputs)

    def _takes_cake(self, q, metadata, forward_args) -> bool:
        return (
            forward_args.attention_input_type == AttentionInputType.generation_only
            and metadata.shared_plan is None
            and self.attention is not None
            and not self.attention.sparse_params.use_packed_sparse_attention
            and q.is_cuda
            and cake_decode.cake_available(q.device.index)
        )
