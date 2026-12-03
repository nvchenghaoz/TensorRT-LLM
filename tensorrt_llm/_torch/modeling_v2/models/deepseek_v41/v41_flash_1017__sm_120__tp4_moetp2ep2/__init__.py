# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-1017 / sm_120 / tp4 with moe_tp2 x moe_ep2 (four RTX PRO 6000 per instance)."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops

# torch.ops.mv2_deepseek_v41_v41_flash_1017_sm_120_tp4_moetp2ep2 (csrc/)
native_ops = load_target_ops(__name__)
