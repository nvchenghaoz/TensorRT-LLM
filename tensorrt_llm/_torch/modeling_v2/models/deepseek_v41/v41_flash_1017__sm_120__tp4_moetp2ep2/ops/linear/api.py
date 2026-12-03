# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate-and-fallback entry points for the dense FP8 linears at decode and mid batch sizes (M 9..128).

Every entry point returns None when it does not apply; the caller then runs its existing path unchanged. Row counts
M <= 8 always return None (the MoE's decode shared-expert block split, ``ops/fp8_shared_decode``, serves them).

  SharedExpertProjection (build_shared_expert(gated_mlp)):
    __call__(x) -> unscaled shared-expert output | None     M 9..128
        M <= 32: w1 / w3 split-K with swiglu folded into the reduce (one dual launch at M <= 16), w2 split-K.
        M 33..128: x quantized once for w1 / w3, swiglu's launch writes w2's codes, GEMMs on their arms.
  linear_fp8(x, lin) -> BF16 | None                 generic: split-K at M 9..32, quant + arm at 33..128

CUDA graphs: every builder warms (compiles Triton variants for the M classes, resolves the M = 128 FlashInfer arms,
allocates the split-K counter pool) eagerly; while capturing, an entry point accepts only row counts it already ran
eagerly (TensorRT-LLM's graph runner warms each batch size before capturing it), so nothing compiles, resolves or
allocates the counter pool inside a capture.
"""

from __future__ import annotations

import torch

from . import linear_epi as _epi
from . import linear_fp8_smallm as _lsm
from . import mm_arms as _arms
from .elementwise import swiglu_fp8_swz
from .quant import quant_act
from .weights import Fp8Weight, from_block128

MIN_M = 9  # M <= 8: TRT-LLM's native low-M paths
SMALLM_MAX = 32  # split-K Triton range (engine SMALLM_MAX / EPI_MAX_T)
MIDM_MAX = 128  # FlashInfer arm range (engine MIDM_MAX; the M = 128 decode graph bucket)
WO_MAX_M = (
    128  # wo_a's mid kernel serves up to 1023 rows in the engine; kept to the decode range here
)
WARM_MS = (
    MIN_M,
    16,
    17,
    32,
    33,
    MIDM_MAX,
)  # Triton int-specialization classes x BM, plus the arm graph bucket


def _sm120() -> bool:
    try:
        from tensorrt_llm._utils import get_sm_version

        return get_sm_version() == 120
    except Exception:  # noqa: BLE001
        return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def mm_codes(xq: torch.Tensor, xs: torch.Tensor, lin: Fp8Weight) -> torch.Tensor:
    """GEMM on already-quantized activations (E4M3 codes + flat swizzled scales): the mm_arms arm when one serves
    this signature, else TRT-LLM's flashinfer_mm_mxfp8 (same operands; CUTLASS above M = 32)."""
    out = _arms.mm(xq, xs, lin.weight, lin.scale_swz)
    if out is None:
        out = torch.ops.trtllm.flashinfer_mm_mxfp8(
            xq, xs, lin.weight, lin.scale_swz, torch.bfloat16
        )
    return out


def linear_fp8(x: torch.Tensor, lin: Fp8Weight) -> torch.Tensor | None:
    """x [M, K] BF16 -> x @ W^T BF16 [M, N] for MIN_M <= M <= MIDM_MAX, else None."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != lin.k:
        return None
    m = x.shape[0]
    if MIN_M <= m <= SMALLM_MAX and _lsm.supported(lin.weight, lin.scale32):
        return _lsm.linear_fp8_smallm(x.contiguous(), lin.weight, lin.scale32)
    if SMALLM_MAX < m <= MIDM_MAX and lin.scale_swz is not None and lin.k % 32 == 0:
        xq, xs = quant_act(x, swizzle=True)
        return mm_codes(xq, xs, lin)
    return None


# ---- shared expert ------------------------------------------------------------------------------------------------


class SharedExpertProjection:
    """GatedMLP (FP8 128x128 block scales, plain SwiGLU) on the ported kernels: unscaled [M, hidden] output."""

    def __init__(self, se) -> None:
        gu, dn = se.gate_up_proj, se.down_proj
        if getattr(se, "split_gate_up", False) or se.activation is not torch.nn.functional.silu:
            raise ValueError("needs the fused gate_up projection and SiLU")
        if hasattr(se, "_is_plain_swiglu") and not se._is_plain_swiglu():
            raise ValueError("needs plain SwiGLU (alpha / beta unset)")
        for lin in (gu, dn):
            if not getattr(lin, "has_fp8_block_scales", False) or lin.bias is not None:
                raise ValueError("needs bias-free FP8 block-scale projections")
        two_i, hidden = gu.weight.shape
        n_out, inter = dn.weight.shape
        if two_i != 2 * inter or n_out != hidden or inter % 128:
            raise ValueError(
                f"unsupported shared-expert shapes {tuple(gu.weight.shape)} / {tuple(dn.weight.shape)}"
            )
        gate_up = from_block128(gu.weight, gu.weight_scale, with_swizzled=True)
        self.w1 = gate_up.rows(0, inter)
        self.w3 = gate_up.rows(inter, 2 * inter)
        self.w2 = from_block128(dn.weight, dn.weight_scale, with_swizzled=True)
        for lin in (self.w1, self.w3, self.w2):
            if not _lsm.supported(lin.weight, lin.scale32) or lin.scale_swz is None:
                raise ValueError("a shared-expert weight is not served by the split-K kernel")
        self.limit = getattr(se, "swiglu_limit", None)
        self.hidden = hidden
        self._seen: set = set()

    def accepts(self, x: torch.Tensor) -> bool:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self.hidden:
            return False
        m = x.shape[0]
        return MIN_M <= m <= MIDM_MAX and (not _capturing() or m in self._seen)

    def __call__(self, x: torch.Tensor):
        if not self.accepts(x):
            return None
        x = x.contiguous()
        m = x.shape[0]
        if m <= SMALLM_MAX:
            h = _epi.linear_fp8_swiglu(
                x, self.w1.weight, self.w1.scale32, self.w3.weight, self.w3.scale32, self.limit
            )
            y = _lsm.linear_fp8_smallm(h, self.w2.weight, self.w2.scale32)
        else:
            xq, xs = quant_act(x, swizzle=True)
            g = mm_codes(xq, xs, self.w1)
            u = mm_codes(xq, xs, self.w3)
            hq, hs = swiglu_fp8_swz(g, u, self.limit)
            y = mm_codes(hq, hs, self.w2)
        if not _capturing():
            self._seen.add(m)
        return y

    def warmup(self, device, ms=WARM_MS) -> None:
        if _capturing():
            return
        _lsm.ensure_counter_pool(device)
        for m in ms:
            self(torch.zeros((m, self.hidden), dtype=torch.bfloat16, device=device))
        torch.cuda.synchronize(device)


def build_shared_expert(se, warmup: bool = True):
    """SharedExpertProjection for a GatedMLP shared expert (SM120, FP8 block scales), or None."""
    if _capturing() or not _sm120() or se is None:
        return None
    try:
        proj = SharedExpertProjection(se)
        if warmup:
            proj.warmup(se.gate_up_proj.weight.device)
        return proj
    except Exception as e:  # noqa: BLE001
        try:
            from tensorrt_llm.logger import logger

            logger.warning_once(
                f"dsv41 ops.linear shared expert unavailable ({e!r})", key="dsv41_linear_shared"
            )
        except Exception:  # noqa: BLE001
            pass
        return None
