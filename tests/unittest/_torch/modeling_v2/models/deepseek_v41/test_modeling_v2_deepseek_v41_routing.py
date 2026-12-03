# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 ModelCore routing, driven by synthetic configs on CPU."""

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm.llmapi.llm_args import (
    MoeConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_SM120 = (12, 0)
_DUMMY_MODEL = "/tmp/dummy_model"
_CORE = (
    "models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.modeling."
    "ModelingV2DeepseekV41Flash1017Sm120Tp4Moetp2ep2"
)
_TP4_MOETP2EP2 = dict(world_size=4, tp_size=4, moe_tp_size=2, moe_ep_size=2, gpus_per_node=4)


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved ModelCore class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture
def capability(monkeypatch):
    """Route as if this were the given GPU, wherever the test actually runs (sm_120 unless set)."""
    current = {"value": _SM120}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: current["value"])
    return current


def _llm_args(mode: str, **kwargs) -> TorchLlmArgs:
    return TorchLlmArgs(model=_DUMMY_MODEL, modeling_v2=mode, **kwargs)


def _flash_config(architecture="DeepseekV41ForConditionalGeneration", **text_overrides):
    """The config DeepSeek-V4.1-Flash-1017's config.json declares, cut to the routed fields.

    The engine's config loader builds ``text_config`` as a config object (``DeepseekV41Config``),
    not a dict, so the synthetic config does the same.
    """
    text_config = dict(
        model_type="deepseek_v41_text", num_hidden_layers=40, hidden_size=5120, n_routed_experts=384
    )
    text_config.update(text_overrides)
    return PretrainedConfig(
        architectures=[architecture],
        model_type="deepseek_v41",
        text_config=PretrainedConfig(**text_config),
    )


def _model_config(pretrained_config, spec_config=None, **mapping_kwargs):
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**(mapping_kwargs or _TP4_MOETP2EP2)),
        spec_config=spec_config,
    )


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize(
    "architecture", ["DeepseekV41ForConditionalGeneration", "DeepseekV41ForCausalLM"]
)
def test_flash_tp4_moetp2ep2_on_sm120_routes_to_the_core(capability, mode, architecture):
    """Both checkpoint architectures land on the one text-only ModelCore."""
    config = _model_config(_flash_config(architecture))
    assert _qualified(modeling_v2_resolve(config, _llm_args(mode))) == _CORE


def test_default_mode_keeps_the_builtin_model(capability):
    """The ModelCore is opt-in (``@disable_v2_by_default``) until it replaces the built-in model."""
    assert modeling_v2_resolve(_model_config(_flash_config()), TorchLlmArgs(model=_DUMMY_MODEL)) is None


@pytest.mark.parametrize(
    "sm, text_overrides, mapping_kwargs, missed",
    [
        ((10, 0), {}, {}, r"compute capability \(10, 0\)"),
        (_SM120, dict(num_hidden_layers=61), {}, r"config shape \(61, 5120, 384\)"),
        (_SM120, {}, dict(world_size=4, tp_size=4, moe_ep_size=4, gpus_per_node=4), "moe_tp=1 moe_ep=4"),
        (_SM120, {}, dict(world_size=4, tp_size=4, moe_tp_size=4, gpus_per_node=4), "moe_tp=4 moe_ep=1"),
        (
            _SM120,
            {},
            dict(world_size=4, tp_size=4, moe_tp_size=2, moe_ep_size=2, enable_attention_dp=True, gpus_per_node=4),
            "attention_dp=True",
        ),
        (_SM120, {}, dict(world_size=8, tp_size=8, moe_tp_size=2, moe_ep_size=4), "world_size=8"),
        (
            _SM120,
            {},
            dict(world_size=4, tp_size=4, moe_tp_size=2, moe_ep_size=2, gpus_per_node=2),
            "nodes of 2 GPUs",
        ),
    ],
    ids=["sm100", "other-shape", "tp4-ep4", "tp4-moetp4", "attention-dp", "tp8", "two-nodes"],
)
def test_near_misses_fall_back_under_auto_and_raise_under_require(
    capability, sm, text_overrides, mapping_kwargs, missed
):
    """Each requirement the ModelCore has is checked in ``route``, and the refusal names it."""
    capability["value"] = sm
    config = _model_config(_flash_config(**text_overrides), **mapping_kwargs)
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _llm_args("require"))


def test_eplb_is_refused(capability):
    """The ModelCore implements no EPLB mode, so the resolver refuses an EPLB deployment."""
    llm_args = _llm_args(
        "require",
        moe_config=MoeConfig(load_balancer=MoeLoadBalancerConfig(num_slots=384 + 8)),
    )
    config = _model_config(_flash_config())
    config = ModelConfig(
        pretrained_config=config.pretrained_config,
        mapping=config.mapping,
        moe_load_balancer=llm_args.moe_config.load_balancer,
    )
    with pytest.raises(ValueError, match="EPLB"):
        modeling_v2_resolve(config, llm_args)


def test_speculative_decoding_is_refused(capability):
    """The ModelCore runs without speculative decoding; the built-in model keeps DSpark."""
    config = _model_config(_flash_config(), spec_config=MTPDecodingConfig(max_draft_len=3))
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="speculative decoding"):
        modeling_v2_resolve(config, _llm_args("require"))
