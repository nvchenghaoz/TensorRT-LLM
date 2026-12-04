# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed-MoE operations ported from cz-inference-engine (czie) main 04989526.

* ``weights``: views of the routed experts' MXFP4 weights and TRT-LLM's 128x4-swizzled UE8M0 scales (no copies),
  shared by every czie-ported routed-MoE path, and the shared expert's TP slice.
* decode (9..128 tokens), router and shared-expert TP split:
  ``router`` (gate_bf16, gate_route), ``decode`` (routed_moe_decode -> ``pairs`` / ``persist``, warmup),
  ``shared_tp`` (shared_tp_partial), ``combine`` (partials_to_bf16), helpers ``route``, ``pdl``, ``helpers``.
"""
