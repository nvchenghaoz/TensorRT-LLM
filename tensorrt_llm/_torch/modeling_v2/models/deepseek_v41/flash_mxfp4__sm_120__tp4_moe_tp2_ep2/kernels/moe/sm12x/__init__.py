# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM12x MXFP8 x MXFP4 routed-expert decode chain (1..128 rows): FlashInfer's SM12x CuTe DSL MoE kernels,
adapted for this target.

- ``mxfp8_q0_route``: route (global expert ids, rank-local remap) + MXFP8 q0, zero-filling the q1/sf1/out buffer;
- ``fc12_fused``: the persistent fc1 + SwiGLU + q1 + fc2 + routing-weight scatter decode kernel; its fc1 phase is
  ``fc1_act_q1``'s split-K swap-AB code (``split_k``);
- ``sf128x4`` / ``sf128x4_config``: both GEMMs read TensorRT-LLM's stored 128x4-swizzled UE8M0 expert scales in
  place (no re-laid copy).

Everything else comes unmodified from the stock FlashInfer install.
"""
