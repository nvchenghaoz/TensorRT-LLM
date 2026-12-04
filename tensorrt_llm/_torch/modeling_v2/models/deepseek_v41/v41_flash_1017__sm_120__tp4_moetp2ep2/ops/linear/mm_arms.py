# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer mm_mxfp8 arms for the FP8 linears above the split-K range (32 < M <= 128, and listed prefill M).

Port of the engine's fast_ops.py dispatch (MIDM_TABLE / MIDM_OTHER / _midm_arm, PREFILL_ARMS, _mid_resolve /
_mm_mid / _mm_prefill) at its shipped settings (DSV41_MM_TACTICS=fixed,
DSV41_MIDM_SH13_128=fx64x64, DSV41_PREFILL_ARMS=1), as constants. The TBO, first-sight family reuse and TP-burst
pieces are not ported.

An arm is (backend, tactic): 'cudnn' / 'cutlass' = mm_mxfp8's own runner object of that backend at the listed tactic
(validated against the runner's tactic list, else its default -1). Operands are mm_mxfp8's: E4M3 [M, K] codes with the
flat swizzled 1x32 UE8M0 scales (quant.quant_act(x, swizzle=True) / TRT-LLM's mxfp8_quantize(x, True)) and the
weight [N, K] with its 1-D swizzled 1x32 scales (TRT-LLM's MXFP8 Linear.weight_scale).
Resolution (one mm_mxfp8 call observing AutoTuner.choose_one for the runner objects, as the engine does) happens on
the first EAGER call per operand signature outside FlashInfer's tuning mode; during a capture or a tuning pass an
unresolved signature returns None (the caller runs its existing GEMM) and stays unresolved, so a later eager call
outside tuning still resolves it. The arm is a pure function of (M, N, K), so a graph replay and its eager twin run
the same kernel.

Race-freedom (engine experiments/czeo/midm_stage1.py, jobs 1972/1978): stock b12x multi-stage tiles at these M vary
beside a concurrent copy stream (1..26 of 30 calls), so no arm here uses them; cuDNN and CUTLASS were 0/30 beside a
copy stream and beside a cuBLAS GEMM stream at every TP4 site. cuDNN writes its workspace, so each cuDNN
call gets its own stream-ordered workspace; CUTLASS does not write it and keeps mm_mxfp8's shared buffer.
Numerics: every arm computes the same exact products with FP32 accumulation in its K order (class 'reordered').
"""

from __future__ import annotations

import torch

from tensorrt_llm.logger import logger

SMALLM_MAX = 32
MIDM_MAX = 128
MIDM_GRAPH_M = 128
PREFILL_MIN_M = 512
MM_TACTICS_FIXED = True  # engine DSV41_MM_TACTICS=fixed (shipped)
PREFILL_ARMS_ON = True  # engine DSV41_PREFILL_ARMS=1 (shipped)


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
    (1024, 1280): ("cudnn", -1),  # engine indexer wq_b (rank rows)
    (5120, 2048): ("cutlass", 2),  # wo_b (rank cols)
    (2304, 5120): ("cudnn", (0, ())),  # engine shared w1 / w3
    (5120, 2304): ("cutlass", 1),  # engine shared w2
    (25600, 6144): ("cudnn", (0, ())),  # engram wkv
}
# other M (eager mixed steps): CUTLASS with the M = 64 column's fastest tactic (job 1978; its default -1 is up to 3x
# slower there, job 2014)
MIDM_OTHER: dict[tuple, tuple] = {(1280, 5120): ("cutlass", 0), (512, 5120): ("cutlass", -1)}
MIDM_OTHER_DEFAULT = ("cutlass", 1)
# M >= PREFILL_MIN_M: CUTLASS tactic 4 (5) where the engine measured it faster than FlashInfer's default plan
# beyond both IQRs (us main -> CUTLASS t4, eager, L2-cold real weights); each range's ends are measured wins.
_CT4 = ("cutlass", 4)
PREFILL_ARMS: dict[tuple, tuple] = {
    # wq_a: 1280 57.1 -> 43.2, 2048 57.8 -> 48.9, 2304 63.7 -> 52.6, 3840 117.8 -> 88.3, 4096 114.9 -> 89.5
    (1280, 5120): ((1280, 2304, _CT4), (3840, 4608, _CT4)),
    # wkv: 3072 56.2 -> 42.4, 4096 55.9 -> 45.3, 4608 57.5 -> 46.1
    (512, 5120): ((3072, 4608, _CT4),),
    # wq_b (rank rows): 640 31.5 -> 28.5, 1024 46.7 -> 39.9, 2048 81.0 -> 69.9, 4096 151.4 -> 132.1
    (8192, 1280): ((640, 4608, _CT4),),
    # indexer wq_b, replicated: 512 16.0 -> 14.1, 640 16.4 -> 14.9; 2048 43.3 -> 37.5, 2112 43.0 -> 38.1
    (4096, 1280): ((512, 640, _CT4), (2048, 2112, _CT4)),
    # full wq_b of a burst-DP step, CUTLASS t5: 2049 317.7 -> 274.2, 2112 299.8 -> 275.0
    (32768, 1280): ((2048, 2112, ("cutlass", 5)),),
    # wo_b (rank cols): 1024 48.5 -> 40.8, 2048 82.9 -> 77.6, 4096 160.8 -> 131.1, 4608 168.1 -> 138.3
    (5120, 2048): ((1024, 4608, _CT4),),
    # engine shared w1 / w3: 768 52.8 -> 40.4, 1280 57.8 -> 48.1; 2048 108.3 -> 87.5; 3072 143.2 -> 132.9
    (2304, 5120): ((768, 1280, _CT4), (2048, 2560, _CT4), (3072, 4608, _CT4)),
    # engine shared w2: 1024 50.8 -> 43.0, 2048 88.1 -> 82.1, 4096 174.3 -> 140.5
    (5120, 2304): ((1024, 4608, _CT4),),
    # engram wkv: 512 295.5 -> 260.7, 2048 1145 -> 921, 4096 2369 -> 1916
    (25600, 6144): ((512, 4608, _CT4),),
}

_MID_CLASS = {"cudnn": "CudnnMmMxfp8GemmRunner", "cutlass": "CutlassMxfp8GemmRunner"}
_ARMS: dict[tuple, tuple | None] = {}
_RUNNERS: dict[
    tuple, tuple | None
] = {}  # signature -> (runner, tactic, own ws bytes, shared ws) or None (failed)


def _bucket(entries, m: int):
    for lo, hi, t in entries:
        if lo <= m <= hi:
            return t
    return None


def midm_arm(m: int, n: int, k: int) -> tuple:
    """(backend, tactic) for SMALLM_MAX < m <= MIDM_MAX."""
    key = ("mid", m, n, k)
    arm = _ARMS.get(key)
    if arm is None:
        if m == MIDM_GRAPH_M and (n, k) in MIDM_TABLE:
            arm = MIDM_TABLE[(n, k)]
        else:
            arm = MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT)
        _ARMS[key] = arm
    return arm


def large_arm(m: int, n: int, k: int):
    """(backend, tactic) for m > MIDM_MAX from PREFILL_ARMS at m >= PREFILL_MIN_M, or None: the caller's existing
    GEMM (TensorRT-LLM: CUTLASS above M = 32)."""
    key = ("large", m, n, k)
    if key not in _ARMS:
        arm = None
        if PREFILL_ARMS_ON and MM_TACTICS_FIXED and m >= PREFILL_MIN_M:
            arm = _bucket(PREFILL_ARMS.get((n, k), ()), m)
        _ARMS[key] = arm
    return _ARMS[key]


def arm_for(m: int, n: int, k: int):
    if SMALLM_MAX < m <= MIDM_MAX:
        return midm_arm(m, n, k)
    if m > MIDM_MAX:
        return large_arm(m, n, k)
    return None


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
    return MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT) if m <= MIDM_MAX else None


# ((m, n, k), operand signature) -> (runner, tactic, own ws bytes, shared ws), or None: no arm can run it here
_SERVED: dict[tuple, tuple | None] = {}


def resolved(m: int, n: int, k: int) -> bool:
    """Whether some operand signature at (m, n, k) was resolved eagerly to a runnable arm (a capture serves it)."""
    return any(key[0] == (m, n, k) and v is not None for key, v in _SERVED.items())


def mm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w8: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor | None = None,
):
    """xq [M, K] E4M3 @ w8 [N, K]^T (swizzled 1x32 scales) -> BF16 [M, N] on arm_for(M, N, K); None when no arm
    serves this signature (no table row, the arm cannot run here, or first seen during a capture)."""
    m, k = xq.shape
    n = w8.shape[0]
    arm = arm_for(m, n, k)
    if arm is None:
        return None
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
    if out is None:
        out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    wsp = torch.empty(ws_bytes, device=xq.device, dtype=torch.uint8) if ws_bytes else shared_ws
    runner.forward([xq, w8.t(), xs, ws, torch.bfloat16, out, wsp], tactic=tactic)
    return out


def report() -> list:
    """[(M, N, K), runner class, tactic, own workspace bytes] of every served signature (diagnostics)."""
    rows = []
    for key, v in _SERVED.items():
        if v is not None:
            rows.append([key[0], type(v[0]).__name__, repr(v[1]), v[2]])
    return sorted(rows, key=repr)
