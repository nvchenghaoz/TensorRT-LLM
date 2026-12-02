# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a DeepseekV41ForCausalLM or DeepseekV41ForConditionalGeneration config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployment the ModelCore below was written for. When none
fits it raises ``NoTarget`` stating those facts. In ``auto`` the engine then
uses the built-in DeepSeek-V4.1 implementation; in ``require`` it raises that
error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from ..._router_index import NoTarget, routes

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_SM120 = (12, 0)

# (layers, hidden, routed experts) of DeepSeek-V4.1-Flash. Shape-sniffing also
# matches fine-tunes of the same shape; the accuracy test pins the checkpoint.
_SHAPE = (40, 5120, 384)


@routes("DeepseekV41ForCausalLM", "DeepseekV41ForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the ModelCore class for this deployment, or raise ``NoTarget`` saying why none fits.

    The ModelCore is imported where it is returned, so declining costs no import
    of modeling code.
    """
    pretrained_config = model_config.pretrained_config
    text_config = getattr(pretrained_config, "text_config", None) or pretrained_config
    mapping = model_config.mapping
    shape = (
        getattr(text_config, "num_hidden_layers", None),
        getattr(text_config, "hidden_size", None),
        getattr(text_config, "n_routed_experts", None),
    )
    if compute_capability != _SM120 or shape != _SHAPE:
        raise NoTarget(
            f"compute capability {compute_capability}, config shape {shape}; the "
            f"deepseek_v41 ModelCore is DeepSeek-V4.1-Flash {_SHAPE} on sm120"
        )

    # tp4_moetp2ep2: attention heads split four ways; the routed experts split
    # into two expert-parallel groups, each split two ways over the expert
    # intermediate dimension. It fixes the weight layout, which is why it
    # selects a ModelCore rather than a per-step branch.
    split = (
        f"world_size={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} "
        f"cp={mapping.cp_size} attention_dp={mapping.enable_attention_dp} "
        f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size}"
    )
    tp4_moetp2ep2 = (
        mapping.world_size == 4
        and mapping.tp_size == 4
        and mapping.moe_tp_size == 2
        and mapping.moe_ep_size == 2
        and not mapping.enable_attention_dp
        and mapping.pp_size == 1
        and mapping.cp_size == 1
    )
    if not tp4_moetp2ep2:
        raise NoTarget(
            f"parallel layout {split}; the deepseek_v41 ModelCore is tp4 with moe_tp2 x "
            "moe_ep2, without attention DP, pipeline or context parallelism"
        )
    if mapping.gpus_per_node < mapping.world_size:
        raise NoTarget(
            f"parallel layout {split} across nodes of {mapping.gpus_per_node} GPUs; the "
            "deepseek_v41 ModelCore runs its four ranks on one node"
        )

    spec_config = model_config.spec_config
    if spec_config is not None:
        raise NoTarget(
            f"speculative decoding {spec_config.spec_dec_mode.name}; the deepseek_v41 "
            "ModelCore runs without speculative decoding"
        )

    from .v41_flash_1017__sm_120__tp4_moetp2ep2.modeling import (
        ModelingV2DeepseekV41Flash1017Sm120Tp4Moetp2ep2,
    )

    return ModelingV2DeepseekV41Flash1017Sm120Tp4Moetp2ep2
