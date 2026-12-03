# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Whole-model gate for the deepseek_v41 modeling_v2 ModelCore v41_flash_1017__sm_120__tp4_moetp2ep2.

The test passes ``modeling_v2="require"`` to ``LLM``: under ``"auto"`` a
configuration that missed the ModelCore's routing would quietly fall back to
the built-in implementation, pass, and report the built-in model's score as the
ModelCore's. The mode is an LLM API argument, so it reaches every rank.

The run uses the shared DeepSeek-V4.1 GSM8K gate (``defs/deepseek_v41_gsm8k.py``)
that the built-in model's DeepSeek-V4.1 tests use. The engine settings are this
ModelCore's sm120 serving settings, with the model's own attention, KV cache and
MoE defaults: the shared serving baseline (``defs/deepseek_v41_serving.py``) pins
CSA2 FP8 staging and a CUTLASS MoE tactic, which need Blackwell-datacenter kernels.
"""

import os
from pathlib import Path

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version

from .....conftest import llm_models_root
from .....deepseek_v41_gsm8k import GSM8K_TEST_TIMEOUT, evaluate_gsm8k
from .....deepseek_v41_serving import MAX_SEQ_LEN, baseline_env
from ....accuracy_core import LlmapiAccuracyTestHarness
from ..._env import scoped_env_overrides


class TestModelingV2DeepseekV41Flash1017Sm120Tp4Moetp2ep2(LlmapiAccuracyTestHarness):
    """DeepSeek-V4.1-Flash-1017 / sm_120 / tp4 with moe_tp2 x moe_ep2, without speculative decoding."""

    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash-1017"

    @pytest.mark.skipif(
        get_sm_version() != 120, reason="the ModelCore is certified on sm_120 only"
    )
    @pytest.mark.skip_less_device(4)
    @pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
    def test_gsm8k(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # Experimental V4.1 switches in the caller's environment would change what is measured.
        for name in set(os.environ) - set(baseline_env(dict(os.environ))):
            monkeypatch.delenv(name)
        kwargs = dict(
            tensor_parallel_size=4,
            moe_tensor_parallel_size=2,
            moe_expert_parallel_size=2,
            pipeline_parallel_size=1,
            enable_attention_dp=False,
            trust_remote_code=True,
            custom_tokenizer="deepseek_v41",
            # The gate submits 8 requests at a time with prompts up to MAX_SEQ_LEN.
            max_batch_size=8,
            max_num_tokens=8192,
            max_seq_len=MAX_SEQ_LEN,
            enable_chunked_prefill=True,
            speculative_config=None,
            kv_cache_config={"tokens_per_block": 128, "free_gpu_memory_fraction": 0.5},
            cuda_graph_config={"enable_padding": True, "batch_sizes": [1, 2, 4, 8]},
        )
        with (
            scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                env_overrides=rank_env,
                **kwargs,
            ) as llm,
        ):
            evaluate_gsm8k(llm, tmp_path)
