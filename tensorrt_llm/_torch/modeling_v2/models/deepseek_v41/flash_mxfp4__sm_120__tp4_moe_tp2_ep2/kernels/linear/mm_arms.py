# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer mm_mxfp8 arms for the attention's FP8 linears above the split-K range (32 < M <= 128).

Port of the engine's fast_ops.py dispatch (MIDM_TABLE / MIDM_OTHER / _midm_arm, _mid_resolve / _mm_mid) at its
shipped settings (DSV41_MM_TACTICS=fixed, DSV41_MIDM_SH13_128=fx64x64), as constants, through the
DeepSeek-V4.1-Flash-1017 SM120 ModelCore's ``ops/linear/mm_arms.py`` (its prefill arms are not here).

An arm is (backend, tactic): 'cudnn' / 'cutlass' = mm_mxfp8's own runner object of that backend at the listed tactic
(validated against the runner's tactic list, else its default -1). Operands are mm_mxfp8's: E4M3 [M, K] codes with the
flat swizzled 1x32 UE8M0 scales (quant.quant_act(x, swizzle=True) / TRT-LLM's mxfp8_quantize(x, True)) and the
weight [N, K] with its 1-D swizzled 1x32 scales (TRT-LLM's MXFP8 Linear.weight_scale).
Resolution (one mm_mxfp8 call observing AutoTuner.choose_one for the runner objects, as the engine does) happens on
the first EAGER call per operand signature outside FlashInfer's tuning mode (the engine's warmup, part of load); during
a capture or a tuning pass an unresolved signature returns None (the caller runs trtllm::flashinfer_mm_mxfp8 on the
same operands) and stays unresolved, so a later eager call outside tuning still resolves it. The arm is a pure function
of (M, N, K), so a graph replay and its eager twin run the same kernel.

Race-freedom (engine experiments/czeo/midm_stage1.py, jobs 1972/1978): stock b12x multi-stage tiles at these M vary
beside a concurrent copy stream (1..26 of 30 calls), so no arm here uses them; cuDNN and CUTLASS were 0/30 beside a
copy stream and beside a cuBLAS GEMM stream at every TP4 site. cuDNN writes its workspace, so each cuDNN
call gets its own stream-ordered workspace; CUTLASS does not write it and keeps mm_mxfp8's shared buffer.
Numerics: every arm computes the same exact products with FP32 accumulation in its K order (class 'reordered').
"""

from __future__ import annotations

import torch

from tensorrt_llm.logger import logger

MIDM_GRAPH_M = 128


# 32 < M <= MIDM_MAX (decode buckets 33..128 replay the padded M = 128 graph). Per (N, K) at M = MIDM_GRAPH_M, the arm
# with the fastest M = 128 graph replay (engine job 1978, us: floor | b12x default | cutlass | cudnn):
#   wq_a 1280x5120 4.35 | 13.25 | 15.13 | 10.08    wkv 512x5120 1.74 | 12.96 | 14.77 | 6.40
#   wq_b 8192x1280 6.96 | 12.66 | 12.01 | 11.29    idx wq_b 1024x1280 0.87 | 4.03 | 5.24 | 4.55
#   wo_b 5120x2048 6.96 | 10.67 | 12.29 | 15.17    w1/w3 2304x5120 7.83 | 15.6 | 15.7 | 14.2
#   w2 5120x2304 7.83 | 11.76 | 12.69 | 15.46      engram wkv 25600x6144 104 | 137 | 136 | 133
MIDM_TABLE: dict[tuple, tuple] = {
    (1280, 5120): ("cudnn", (0, ())),  # wq_a
    (512, 5120): ("cudnn", (0, ())),  # wkv
    (8192, 1280): ("cudnn", -1),  # wq_b (rank rows)
    (5120, 2048): ("cutlass", 2),  # wo_b (rank cols)
    # The Engram WKV shard (this rank's 6400 of 25600 columns at tp4), cold L2, us at M = 1 / 8 / 64 / 128: CUTLASS -1
    # (mm_mxfp8's untuned default) 177 / 155 / 76 / 77, tactic 1 55 / 56 / 58 / 71, tactic 3 60 / 60 / 63 / 63; below
    # 128 rows tactic 1 (MIDM_OTHER_DEFAULT). Every tactic's output is bitwise the default's.
    (6400, 6144): ("cutlass", 3),
}
# other M (eager mixed steps): CUTLASS with the M = 64 column's fastest tactic (job 1978; its default -1 is up to 3x
# slower there, job 2014)
MIDM_OTHER: dict[tuple, tuple] = {(1280, 5120): ("cutlass", 0), (512, 5120): ("cutlass", -1)}
MIDM_OTHER_DEFAULT = ("cutlass", 1)
_MID_CLASS = {"cudnn": "CudnnMmMxfp8GemmRunner", "cutlass": "CutlassMxfp8GemmRunner"}
_ARMS: dict[tuple, tuple | None] = {}
_RUNNERS: dict[
    tuple, tuple | None
] = {}  # signature -> (runner, tactic, own ws bytes, shared ws) or None (failed)


def midm_arm(m: int, n: int, k: int) -> tuple:
    """(backend, tactic) for SMALLM_MAX < m <= MIDM_MAX: the table's arm at the M = 128 graph size, else CUTLASS at
    MIDM_OTHER's tactic."""
    key = ("mid", m, n, k)
    arm = _ARMS.get(key)
    if arm is None:
        if m == MIDM_GRAPH_M and (n, k) in MIDM_TABLE:
            arm = MIDM_TABLE[(n, k)]
        else:
            arm = MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT)
        _ARMS[key] = arm
    return arm


def _signature(arm, xq, xs, w8, ws) -> tuple:
    return (
        arm,
        xq.device,
        xq.dtype,
        tuple(xq.shape),
        tuple(xq.stride()),
        w8.dtype,
        tuple(w8.shape),
        tuple(w8.stride()),
        xs.dtype,
        tuple(xs.shape),
        ws.dtype,
        tuple(ws.shape),
    )


def _observe_mm_mxfp8(xq, xs, w8, ws):
    """One flashinfer.mm_mxfp8 call recording AutoTuner.choose_one's (runners, inputs); None when unavailable."""
    import flashinfer
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None
    seen = []
    patched = "choose_one" in tuner.__dict__
    orig = tuner.choose_one

    def observe(*args, **kwargs):
        res = orig(*args, **kwargs)
        seen.append((kwargs.get("runners"), kwargs.get("inputs")))
        return res

    tuner.choose_one = observe
    try:
        try:
            flashinfer.mm_mxfp8(
                xq,
                w8.t(),
                xs,
                ws,
                out_dtype=torch.bfloat16,
                use_8x4_sf_layout=False,
                backend="auto",
            )
        except TypeError:  # an mm_mxfp8 without these keywords: its defaults
            flashinfer.mm_mxfp8(xq, w8.t(), xs, ws, out_dtype=torch.bfloat16)
    finally:
        if patched:
            tuner.choose_one = orig
        else:
            del tuner.choose_one
    return seen[0] if seen else None


def _tuning() -> bool:
    """Whether FlashInfer's autotuner is in tuning mode (a warmup pass profiling its GEMMs): the observation call
    of ``_resolve`` would see no runner then, so the signature is left for a later eager call."""
    try:
        from flashinfer.autotuner import AutoTuner

        return bool(AutoTuner.get().is_tuning_mode)
    except Exception:  # noqa: BLE001  (no FlashInfer: _resolve finds no runner either)
        return False


def _resolve(arm, xq, xs, w8, ws):
    """(runner, tactic, own-workspace bytes or 0, shared workspace) or None (this arm cannot run here)."""
    backend, want = arm
    try:
        obs = _observe_mm_mxfp8(xq, xs, w8, ws)
        if obs is None or not obs[0] or obs[1] is None:
            return None
        runners, inputs = obs
        runner = next((r for r in runners if type(r).__name__ == _MID_CLASS[backend]), None)
        if runner is None:
            return None
        shared_ws = inputs[6]
        tactic = -1
        if want != -1:
            try:
                if want in list(runner.get_valid_tactics(inputs, None)):
                    tactic = want
            except Exception:  # noqa: BLE001  (keep the default plan)
                pass
        ws_bytes = 0
        if backend == "cudnn":
            from flashinfer.gemm import gemm_base as _gb

            a3, b3 = xq.unsqueeze(0), w8.t().unsqueeze(0)
            cdt = _gb._torch_data_type_to_cudnn_data_type
            graph = _gb.build_cudnn_gemm_mxfp8_graph(
                a_shape=a3.shape,
                a_stride=a3.stride(),
                a_type=cdt(xq.dtype),
                b_shape=b3.shape,
                b_stride=b3.stride(),
                b_type=cdt(w8.dtype),
                o_type=cdt(torch.bfloat16),
                block_size=32,
                device=xq.device,
                tactic=tactic,
            )
            ws_bytes = max(
                16,
                int(
                    _gb._get_cudnn_workspace_size(
                        graph, _gb._get_cudnn_plan_index_for_tactic(graph, tactic)
                    )
                ),
            )
        return runner, tactic, ws_bytes, shared_ws
    except Exception as e:  # noqa: BLE001  (another FlashInfer: this arm is not served)
        logger.debug(
            f"mm arm {arm!r} unavailable for N={w8.shape[0]} K={w8.shape[1]} M={xq.shape[0]}: {e!r}"
        )
        return None


def _fallback_arm(arm, m: int, n: int, k: int):
    """The CUTLASS arm tried when ``arm`` cannot be resolved (cuDNN missing)."""
    if arm[0] == "cutlass":
        return None
    return MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT)


# ((m, n, k), operand signature) -> (runner, tactic, own ws bytes, shared ws), or None: no arm can run it here
_SERVED: dict[tuple, tuple | None] = {}


def mm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w8: torch.Tensor,
    ws: torch.Tensor,
):
    """xq [M, K] E4M3 @ w8 [N, K]^T (swizzled 1x32 scales) -> BF16 [M, N] on midm_arm(M, N, K) (32 < M <= 128);
    None when no arm serves this signature (the arm cannot run here, or first seen during a capture or a tuning
    pass)."""
    m, k = xq.shape
    n = w8.shape[0]
    arm = midm_arm(m, n, k)
    skey = ((m, n, k),) + _signature(None, xq, xs, w8, ws)[1:]
    hit = _SERVED.get(skey, ())
    if hit == ():
        if torch.cuda.is_current_stream_capturing() or _tuning():
            return None
        hit = None
        for cand in (arm, _fallback_arm(arm, m, n, k)):
            if cand is None:
                continue
            sig = _signature(cand, xq, xs, w8, ws)
            if sig not in _RUNNERS:
                _RUNNERS[sig] = _resolve(cand, xq, xs, w8, ws)
            hit = _RUNNERS[sig]
            if hit is not None:
                break
        _SERVED[skey] = hit
    if hit is None:
        return None
    runner, tactic, ws_bytes, shared_ws = hit
    out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    wsp = torch.empty(ws_bytes, device=xq.device, dtype=torch.uint8) if ws_bytes else shared_ws
    runner.forward([xq, w8.t(), xs, ws, torch.bfloat16, out, wsp], tactic=tactic)
    return out


def prime(w8: torch.Tensor, ws: torch.Tensor, max_rows: int) -> None:
    """At load (eager, outside any capture): resolve the arm of every row count 1..max_rows against this weight, so a
    decode graph captured later at any of them runs its arm (a signature first seen in a capture runs the untuned
    `trtllm::flashinfer_mm_mxfp8` there)."""
    k = w8.shape[1]
    for m in range(1, max_rows + 1):
        xq, xs = torch.ops.trtllm.mxfp8_quantize(
            torch.zeros(m, k, device=w8.device, dtype=torch.bfloat16), True
        )
        mm(xq, xs, w8, ws)
