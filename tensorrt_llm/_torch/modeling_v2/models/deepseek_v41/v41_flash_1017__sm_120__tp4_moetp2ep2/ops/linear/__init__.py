# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense FP8 / BF16 linears for decode and mid batch sizes (M 9..128), ported from cz-inference-engine.

Every constant is the engine's shipped value; nothing here reads the environment.

Modules:
  api                 gate-and-fallback entry points (AttnInputProjections, AttnOutputProjection,
                      SharedExpertProjection, linear_bf16_decode, linear_fp8); each returns None when it does not
                      apply, and the caller keeps its existing path.
  weights             raw 32x32 UE8M0 scale recovery / expansion and the swizzled 1x32 layout, per Linear.
  linear_fp8_smallm   M <= 32: one Triton split-K GEMM, activation quant in the prologue, MX block-scaled MMA,
                      fixed-order reduce folded into the launch at M <= 16 (self-resetting int32 counters).
  linear_epi          split-K reduce epilogues: + rmsnorm, + swiglu (dual-weight fold), + FP32 widen.
  wo_a_smallm         grouped wo_a with o's FP8 1x32 quant in the prologue (M <= 32) or quant_act + MX GEMM (above).
  linear_bf16_smallm  M 9..16 BF16 split-K for the indexer weights_proj / wk shapes.
  mm_arms             32 < M <= 128 and prefill FlashInfer mm_mxfp8 arms (cuDNN / CUTLASS tactic).
  mxfp8_ws            persistent warp-specialized MXFP8 GEMM (native czie_mxfp8_ws_mm) for the prefill Engram WKV.
  quant, mx_kstep,    shared Triton helpers (DeepSeek act_quant semantics, dot_scaled k-step, rmsnorm / swiglu
  elementwise, pdl    with fused FP8 swizzled-scale epilogues, PDL launch switches).
"""
