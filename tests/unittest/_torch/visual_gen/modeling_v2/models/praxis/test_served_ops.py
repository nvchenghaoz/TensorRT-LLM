# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The served ops of the Praxis-1 target against their references on the GPU (served_checks.py).

Each case runs the checks of one group and fails with the names of the checks that failed. The ops are
those served on SM120 / SM121; the cases skip on other GPUs. The components and checkpoint cases read
``$LLM_MODELS_ROOT`` (``praxis-1-droid``, ``Qwen3.5-2B``, ``Wan2.2-TI2V-5B-Diffusers``) and skip without it.
"""

import os
from pathlib import Path

import pytest
import torch

from . import served_checks as checks

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 12,
        reason="the served kernels are SM120-family kernels",
    ),
]


def _models() -> Path:
    return Path(os.environ.get("LLM_MODELS_ROOT", "/models"))


@pytest.fixture(autouse=True)
def _served_state():
    """The checks flip switches and op selections; each case starts from the defaults and restores them."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import launch
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import ops, settings

    saved_ops = {name: ops.selected(name) for name in ops.registered()}
    saved_settings = settings.snapshot()
    checks.FAILS.clear()
    launch.set_verify(True)
    torch.cuda.set_device(0)
    try:
        with torch.inference_mode():
            yield serving
    finally:
        launch.set_verify(False)
        ops.select(saved_ops)
        settings.apply(saved_settings)


def _assert_passed() -> None:
    failed = list(checks.FAILS)
    assert not failed, f"{len(failed)} checks failed:\n" + "\n".join(failed)


def test_live_window_tables_hold_under_the_served_selection():
    checks.case_served_tables()
    _assert_passed()


def test_served_ops_match_their_references():
    checks.case_ops(torch.device("cuda", 0))
    _assert_passed()


def test_tiny_dit_served_ops_match_the_reference_ops():
    checks.case_tiny_dit(torch.device("cuda", 0))
    _assert_passed()


def test_text_encoder_and_vae_served_ops():
    models = _models()
    if not (models / "Qwen3.5-2B" / "config.json").is_file():
        pytest.skip(f"{models} has no Qwen3.5-2B / Wan2.2-TI2V-5B-Diffusers")
    checks.case_components(models, torch.device("cuda", 0))
    _assert_passed()


def test_checkpoint_served_calls_match_the_reference_calls():
    ckpt = _models() / "praxis-1-droid"
    if not (ckpt / "config.json").is_file():
        pytest.skip(f"no Praxis-1 checkpoint at {ckpt}")
    checks.case_checkpoint(ckpt, torch.device("cuda", 0))
    _assert_passed()
