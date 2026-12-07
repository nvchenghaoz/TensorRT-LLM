# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE decode kernels (1..128 rows) of this target.

* ``sm12x``: the 1..8-row routed experts, FlashInfer's SM12x MXFP8 x MXFP4 decode chain adapted to read
  TensorRT-LLM's stored expert scales in place: the Triton route + MXFP8 q0 and the persistent CuTe DSL fc1 + fc2
  kernel (``fc12_fused``).
* ``czie_router`` / ``czie_persist``: the 9..128-row router (split-K GEMM + routing epilogue) and routed experts
  (one persistent w13 + SwiGLU + w2 launch and the per-token pair reduce), ported from cz-inference-engine.
* ``shared_decode`` (1..8 rows) and ``shared_tp`` (9..128 rows): this rank's piece of the shared expert.

Every self-resetting counter and route workspace these kernels use is allocated at load by the caller and passed
in; the layers share them because their launches are ordered on one stream.
"""
