# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate-and-fallback entry points for the dense FP8 / BF16 linears at decode and mid batch sizes (M 9..128).

Every entry point returns None when it does not apply; the caller then runs its existing path unchanged. Row counts
M <= 8 always return None: the target's low-M kernels serve them (attention/low_m_gemm.py, attention/lowm_wo.py,
ops/fp8_shared_decode.py, ops/small_n_gemv.py).

  AttnInputProjections (Q-A || KV, q_norm, Q-B, index-Q of the CSA2 attention; built from the live parameters):
    __call__(x, want_index_query) -> (qr, q, swa, index_query | None) | None     M 9..128
        M <= 32: wq_a split-K + reduce/q_norm (one launch at split > 1) -> qr; wq_b (and index_wq_b) split-K on qr
                 (activation quant in their prologue); wkv split-K on x. No quantize launches.
        M 33..128: x quantized once (swizzled scales) for wq_a and wkv; q_norm's launch also writes wq_b's codes;
                 each GEMM on its mm_arms arm (cuDNN / CUTLASS tactic), else trtllm::flashinfer_mm_mxfp8.
  AttnOutputProjection (grouped O-A and O-B):
    o_lora(output, positions) -> [M, G*R]      M 9..128: inverse RoPE in place (mla_rope_inplace, as the existing
                                               path), then wo_a_smallm (o's 1x32 quant in its prologue at M <= 32,
                                               quant_act + MX GEMM above)
    o_b(latent) -> this rank's [M, hidden] | None   wo_b: split-K at M <= 32, quant_act + arm at 33..128; the
                                               caller applies O-B's TP reduction
  SharedExpertProjection (build_shared_expert(gated_mlp)):
    __call__(x) -> unscaled shared-expert output | None     M 9..128
        M <= 32: w1 / w3 split-K with swiglu folded into the reduce (one dual launch at M <= 16), w2 split-K.
        M 33..128: x quantized once for w1 / w3, swiglu's launch writes w2's codes, GEMMs on their arms.
  linear_bf16_decode(x, weight) -> BF16 | None     M 9..16 at (32, 5120) / (128, 512) (indexer weights_proj / wk)
  linear_fp8(x, lin) -> BF16 | None                 generic: split-K at M 9..32, quant + arm at 33..128
  engram_wkv_prefill(kv_proj, x) -> BF16 | None     the replicated Engram WKV on the persistent warp-specialized MXFP8
                                                    GEMM (mxfp8_ws) at the M of mxfp8_ws.MXFP8_WS_ARMS (2049..2112)

No path here reaches TensorRT-LLM's autotuned MXFP8 GEMM (mxfp8_query_gemm / mxfp8_gemm_autotuned): the only
fallback GEMM is trtllm::flashinfer_mm_mxfp8, FlashInfer's CUTLASS MXFP8 GEMM, which SM120 runs.

CUDA graphs: every builder warms (compiles Triton variants for the M classes, resolves the FlashInfer arms, allocates
the split-K counter pool) eagerly; while capturing, an entry point accepts only row counts it already ran eagerly
(TensorRT-LLM's graph runner warms each batch size before capturing it), so nothing compiles, resolves or allocates
the counter pool inside a capture.
"""

from __future__ import annotations

import torch

from . import linear_bf16_smallm as _lbs
from . import linear_epi as _epi
from . import linear_fp8_smallm as _lsm
from . import mm_arms as _arms
from . import mxfp8_ws as _ws
from . import wo_a_smallm as _woa
from .elementwise import rmsnorm_fp8_swz, swiglu_fp8_swz
from .quant import quant_act
from .weights import Fp8Weight, from_block128, from_mxfp8, wo_a_weight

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


# ---- CSA2 attention input / output projections --------------------------------------------------------------------


class AttnInputProjections:
    """Q-A || KV, q_norm, Q-B and (optionally) index-Q on the ported kernels.

    ``fused_weight`` / ``fused_scale``: the native MXFP8 Q-A || KV weight [q_rank + kv, hidden] and its 1-D swizzled
    1x32 scales; Q-B and index-Q likewise (views of the live parameters are fine). q_norm is a plain RMSNorm.
    """

    def __init__(
        self,
        fused_weight: torch.Tensor,
        fused_scale: torch.Tensor,
        q_rank: int,
        wq_b_weight: torch.Tensor,
        wq_b_scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        index_weight: torch.Tensor | None = None,
        index_scale: torch.Tensor | None = None,
    ) -> None:
        if q_rank % 128:
            raise ValueError("q_rank must align to 128 to split the fused Q-A || KV weight")
        fused = from_mxfp8(fused_weight, fused_scale)
        self.wq_a = fused.rows(0, q_rank)
        self.wkv = fused.rows(q_rank, fused.n)
        self.wq_b = from_mxfp8(wq_b_weight, wq_b_scale)
        self.index_wq_b = None
        if index_weight is not None:
            self.index_wq_b = from_mxfp8(index_weight, index_scale)
        for lin in (self.wq_a, self.wkv, self.wq_b, self.index_wq_b):
            if lin is not None and (
                lin.scale_swz is None or not _lsm.supported(lin.weight, lin.scale32)
            ):
                raise ValueError("a projection weight is not served by the split-K kernel")
        if self.wq_b.k != q_rank or (self.index_wq_b is not None and self.index_wq_b.k != q_rank):
            raise ValueError("Q-B and index-Q must read the q_rank latent")
        if (
            norm_weight.dtype != torch.bfloat16
            or norm_weight.numel() != q_rank
            or not norm_weight.is_contiguous()
        ):
            raise ValueError("q_norm must be a contiguous BF16 [q_rank] weight")
        self.norm_w = norm_weight
        self.eps = float(eps)
        self.hidden = fused.k
        self._seen: set = set()

    def accepts(self, x: torch.Tensor, want_index_query: bool) -> bool:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self.hidden:
            return False
        m = x.shape[0]
        if not MIN_M <= m <= MIDM_MAX or (want_index_query and self.index_wq_b is None):
            return False
        return not _capturing() or (m, want_index_query) in self._seen

    def __call__(self, x: torch.Tensor, want_index_query: bool):
        """(qr [M, q_rank], q [M, wq_b rows], swa [M, kv], index_query [M, index rows] or None), all BF16
        contiguous, or None. index_query is the raw index_wq_b(qr), before its RoPE."""
        if not self.accepts(x, want_index_query):
            return None
        x = x.contiguous()
        m = x.shape[0]
        index_query = None
        if m <= SMALLM_MAX:
            qr = _epi.linear_fp8_rmsnorm(
                x, self.wq_a.weight, self.wq_a.scale32, self.norm_w, self.eps
            )
            q = _lsm.linear_fp8_smallm(qr, self.wq_b.weight, self.wq_b.scale32)
            if want_index_query:
                index_query = _lsm.linear_fp8_smallm(
                    qr, self.index_wq_b.weight, self.index_wq_b.scale32
                )
            swa = _lsm.linear_fp8_smallm(x, self.wkv.weight, self.wkv.scale32)
        else:
            xq, xs = quant_act(x, swizzle=True)
            latent = mm_codes(xq, xs, self.wq_a)
            qr, qq, qs = rmsnorm_fp8_swz(latent, self.norm_w, self.eps)
            q = mm_codes(qq, qs, self.wq_b)
            if want_index_query:
                index_query = mm_codes(qq, qs, self.index_wq_b)
            swa = mm_codes(xq, xs, self.wkv)
        if not _capturing():
            self._seen.add((m, want_index_query))
        return qr, q, swa, index_query

    def warmup(self, device, ms=WARM_MS) -> None:
        """Eager, before any capture: compile / resolve every path for ``ms``."""
        if _capturing():
            return
        _lsm.ensure_counter_pool(device)
        for m in ms:
            x = torch.zeros((m, self.hidden), dtype=torch.bfloat16, device=device)
            for want in (False, True) if self.index_wq_b is not None else (False,):
                self(x, want)
        torch.cuda.synchronize(device)


class AttnOutputProjection:
    """Inverse RoPE, grouped O-A and (when given) O-B on the ported kernels.

    ``o_a_proj`` [G, R, Din] E4M3 with its 128x128 UE8M0 scale bytes [G, R/128, Din/128]; ``cos_sin`` the inverse
    RoPE table mla_rope_inplace reads ([positions, 2, rope_dim / 2] FP32); the attention output is ``heads`` heads of
    ``head_dim`` channels whose last ``rope_dim`` carry interleaved (GPT-J) RoPE. ``o_b_weight`` / ``o_b_scale``: the
    native MXFP8 O-B [hidden, G*R] and its 1-D swizzled scales, or None (the caller projects the latent itself).
    """

    def __init__(
        self,
        o_a_proj: torch.Tensor,
        o_a_scale_bytes: torch.Tensor,
        cos_sin: torch.Tensor,
        heads: int,
        head_dim: int,
        rope_dim: int,
        o_b_weight: torch.Tensor | None = None,
        o_b_scale: torch.Tensor | None = None,
    ) -> None:
        self.wo_a = wo_a_weight(o_a_proj, o_a_scale_bytes)
        self.groups, _, self.group_width = o_a_proj.shape
        if heads * head_dim != self.groups * self.group_width or not 0 < rope_dim < head_dim:
            raise ValueError("heads * head_dim != groups * group_width")
        if cos_sin.dtype != torch.float32 or cos_sin.dim() != 3 or not cos_sin.is_contiguous():
            raise ValueError(
                "the inverse RoPE table must be contiguous FP32 [positions, 2, rope / 2]"
            )
        if not _lsm.supported(self.wo_a.weight, self.wo_a.scale32):
            raise ValueError("wo_a is not served by the split-K kernel")
        self.heads, self.head_dim, self.rope_dim = heads, head_dim, rope_dim
        self.cos_sin = cos_sin
        self.wo_b = None
        if o_b_weight is not None:
            self.wo_b = from_mxfp8(o_b_weight, o_b_scale)
            if self.wo_b.k != self.wo_a.n or not _lsm.supported(
                self.wo_b.weight, self.wo_b.scale32
            ):
                raise ValueError("wo_b is not served by the split-K kernel")
        self._seen_a: set = set()
        self._seen_b: set = set()

    def accepts(self, output: torch.Tensor, positions: torch.Tensor) -> bool:
        """Every gate of ``o_lora``: checked before ``output`` is rotated in place."""
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            return False
        m = output.shape[0]
        if not MIN_M <= m <= WO_MAX_M or output.numel() != m * self.heads * self.head_dim:
            return False
        if (
            positions.dtype != torch.int32
            or positions.numel() != m
            or not positions.is_contiguous()
            or positions.device != output.device
        ):
            return False
        grouped = output.view(m, self.groups, self.group_width)
        if not _woa.supported(grouped, self.wo_a.weight, self.wo_a.scale32, self.groups):
            return False
        return not _capturing() or m in self._seen_a

    def o_lora(self, output: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """wo_a(inverse_rope(output)) [M, G*R] BF16; ``output`` is rotated IN PLACE (call after ``accepts``)."""
        m = output.shape[0]
        torch.ops.trtllm.mla_rope_inplace(
            output.view(m, self.heads, self.head_dim),
            positions.reshape(-1),
            self.cos_sin,
            self.heads,
            self.head_dim - self.rope_dim,
            self.rope_dim,
            True,
            False,
        )
        latent = _woa.qdq_wo_a_smallm(
            output.view(m, self.groups, self.group_width),
            self.wo_a.weight,
            self.wo_a.scale32,
            self.groups,
        )
        if not _capturing():
            self._seen_a.add(m)
        return latent

    def o_b(self, latent: torch.Tensor) -> torch.Tensor | None:
        """This rank's O-B output [M, hidden] BF16 (no TP reduction), or None: no direct wo_b, or a row count first
        seen during a capture (the caller then runs its O-B Linear)."""
        if self.wo_b is None:
            return None
        m = latent.shape[0]
        if _capturing() and m not in self._seen_b:
            return None
        y = linear_fp8(latent, self.wo_b)
        if y is not None and not _capturing():
            self._seen_b.add(m)
        return y

    def warmup(self, device, ms=WARM_MS) -> None:
        """Eager, before any capture: compile / resolve every path for ``ms`` (no collective is issued)."""
        if _capturing():
            return
        _lsm.ensure_counter_pool(device)
        for m in ms:
            if not MIN_M <= m <= WO_MAX_M:
                continue
            out = torch.zeros((m, self.heads * self.head_dim), dtype=torch.bfloat16, device=device)
            pos = torch.zeros((m,), dtype=torch.int32, device=device)
            if self.accepts(out, pos):
                self.o_b(self.o_lora(out, pos))
        torch.cuda.synchronize(device)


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


# ---- BF16 indexer projections -------------------------------------------------------------------------------------

_BF16_SEEN: set = set()


def linear_bf16_decode(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """x [M, K] BF16 @ weight [N, K]^T BF16 -> [M, N] BF16 for MIN_M <= M <= 16 at the tuned (N, K) (indexer
    weights_proj (32, 5120), wk (128, 512)), else None (the caller's GEMM)."""
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
    ):
        return None
    m, k = x.shape
    n = weight.shape[0]
    if m < MIN_M or not _lbs.served(m, n, k) or weight.shape[1] != k or not weight.is_contiguous():
        return None
    key = (x.device.index, m, n, k)
    if _capturing() and key not in _BF16_SEEN:
        return None
    out = _lbs.linear_bf16_smallm(x.contiguous(), weight)
    if not _capturing():
        _BF16_SEEN.add(key)
    return out


# ---- prefill: the Engram WKV on the persistent MXFP8 GEMM (mxfp8_ws) ----------------------------------------------

_WS_WEIGHT_ATTR = "_czie_mxfp8_ws_weight"  # kv_proj attribute: Fp8Weight (raw 32x32 scales) or None (not eligible)


def _ws_weight(kv_proj) -> Fp8Weight | None:
    """kv_proj's E4M3 weight with raw 32x32 scales recovered from its live swizzled 1x32 scales (cached on the
    module; built on the first eligible eager call, 150 KiB at [25600, 6144]), or None when the Linear is not on
    the compiled MXFP8 path (its dequant reference path would not be bitwise this GEMM)."""
    if hasattr(kv_proj, _WS_WEIGHT_ATTR):
        return getattr(kv_proj, _WS_WEIGHT_ATTR)
    lin = None
    try:
        from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

        method = getattr(kv_proj, "quant_method", None)
        weight = getattr(kv_proj, "weight", None)
        scale = getattr(kv_proj, "weight_scale", None)
        if (
            isinstance(method, MXFP8LinearMethod)
            and getattr(method, "use_cutlass", False)
            and getattr(kv_proj, "bias", None) is None
            and getattr(kv_proj, "dtype", None) == torch.bfloat16
            and weight is not None
            and scale is not None
            and scale.dim() == 1
        ):
            lin = from_mxfp8(weight, scale)
    except Exception as e:  # noqa: BLE001  (not 32x32 block-scaled, unexpected layout: keep the Linear)
        from tensorrt_llm.logger import logger

        logger.warning_once(
            f"dsv41 ops.linear mxfp8_ws engram wkv unavailable ({e!r})", key="dsv41_linear_ws"
        )
        lin = None
    setattr(kv_proj, _WS_WEIGHT_ATTR, lin)
    return lin


def engram_wkv_prefill(kv_proj, x: torch.Tensor) -> torch.Tensor | None:
    """kv_proj(x) for the replicated Engram WKV (EngramFp8Projection, native MXFP8 [N, K]) on mxfp8_ws where
    MXFP8_WS_ARMS lists (M, N, K) (engram wkv: M 2049..2112), else None (the caller runs kv_proj).

    The activation is quantized by the Linear's own op (mxfp8_quantize(x, True)), so only the GEMM changes: exact
    against FlashInfer mm_mxfp8's CUTLASS / b12x arms (one FP32 chain in ascending K, BF16 RNE). Eager only (prefill
    rows are never captured); no collective; a static function of (M, N, K), so every TP rank takes the same branch."""
    if not _ws.ON or x.dtype != torch.bfloat16 or x.dim() < 2:
        return None
    weight = getattr(kv_proj, "weight", None)
    if weight is None or weight.dim() != 2 or x.shape[-1] != weight.shape[1]:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    n, k = weight.shape
    if _ws.arm(x2.shape[0], n, k) is None or _capturing() or not _sm120() or not _ws.available():
        return None
    lin = _ws_weight(kv_proj)
    if lin is None or lin.weight.data_ptr() != weight.data_ptr():
        return None
    xq, xs = torch.ops.trtllm.mxfp8_quantize(x2.contiguous(), True)
    out = _ws.mm_served(xq, xs, lin.weight, lin.scale32)
    if out is None:
        return None
    return out.view(*x.shape[:-1], n)
