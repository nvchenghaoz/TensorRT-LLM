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
"""Whole-model gate for the deepseek_v41 modeling_v2 target flash_mxfp4__sm_120__tp4_moe_tp2_ep2.

The harness is in ``../_common.py``.
"""

import pytest

from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig

from .....conftest import llm_models_root
from .._common import _DeepseekV41Gate, skip_not_sm120


class TestModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2(_DeepseekV41Gate):
    """deepseek-v4.1-flash (native release, MXFP4 experts) / sm_120 / tp4, MoE tp2 x ep2.

    One node of four RTX PRO 6000. The decode CUDA graphs cover 1..128 rows and the batch reaches 128, so the
    concurrent GSM8K requests run every decode token-count range the target serves, from one row to 128.
    """

    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash"
    # The target selects with the engine's exact top-k.
    SPARSE_ATTENTION_CONFIG = {"algorithm": "csa2"}

    @skip_not_sm120
    @pytest.mark.skip_less_device(4)
    @pytest.mark.timeout(7200)
    def test_gsm8k(self, mocker):
        self._gsm8k(
            mocker,
            tensor_parallel_size=4,
            moe_expert_parallel_size=2,
            enable_attention_dp=False,
            moe_config=MoeConfig(backend="CUTLASS"),
            cuda_graph_config=CudaGraphConfig(
                batch_sizes=[1, 2, 4, 8, 16, 32, 64, 128], enable_padding=True
            ),
            max_batch_size=128,
            max_num_tokens=8192,
            max_seq_len=8192,
            kv_cache_config=KvCacheConfig(
                dtype="fp8",
                tokens_per_block=128,
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.5,
            ),
        )
