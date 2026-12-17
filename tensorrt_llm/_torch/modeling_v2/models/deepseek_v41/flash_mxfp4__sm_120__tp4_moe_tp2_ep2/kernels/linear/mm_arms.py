# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer mm_mxfp8 arms for the attention's FP8 linears above the split-K range (32 < M <= MIDM_GRAPH_M = 128).

An arm is (backend, tactic): 'cudnn' / 'cutlass' = mm_mxfp8's own runner object of that backend at the listed tactic
(validated against the runner's tactic list, else its default -1). Operands are mm_mxfp8's: E4M3 [M, K] codes with the
flat swizzled 1x32 UE8M0 scales (quant.quant_act(x, swizzle=True) / TRT-LLM's mxfp8_quantize(x, True)) and the
weight [N, K] with its 1-D swizzled 1x32 scales (TRT-LLM's MXFP8 Linear.weight_scale).
Resolution (one mm_mxfp8 call observing AutoTuner.choose_one for the runner objects, with FlashInfer's tuning mode
off for that call) happens on the first call per operand signature, which is eager: the engine's warmup runs every
decode batch size eagerly before it captures graphs, and a signature first seen during a capture is an assertion
error. The arm is a pure function of (M, N, K) and the installed FlashInfer, so a graph replay and its eager twin run
the same kernel.

Race-freedom: stock b12x multi-stage tiles at these M gave varying results beside a concurrent copy stream (1..26 of
30 calls), so no arm here uses them; cuDNN and CUTLASS were 0/30 beside a
copy stream and beside a cuBLAS GEMM stream at every TP4 site. cuDNN writes its workspace, so each cuDNN
call gets its own stream-ordered workspace; CUTLASS does not write it and keeps mm_mxfp8's shared buffer.
Numerics: every arm computes the same exact products with FP32 accumulation in its K order (class 'reordered').
"""

from __future__ import annotations

import torch

from tensorrt_llm.logger import logger

MIDM_GRAPH_M = 128


# Per (N, K) at M = MIDM_GRAPH_M, the arm with the fastest M = 128 graph replay (us: floor | b12x default | cutlass |
# cudnn):
#   wq_a 1280x5120 4.35 | 13.25 | 15.13 | 10.08    wkv 512x5120 1.74 | 12.96 | 14.77 | 6.40
#   wq_b 8192x1280 6.96 | 12.66 | 12.01 | 11.29    wo_b 5120x2048 6.96 | 10.67 | 12.29 | 15.17
MIDM_TABLE: dict[tuple, tuple] = {
    (1280, 5120): ("cudnn", (0, ())),  # wq_a
    (512, 5120): ("cudnn", (0, ())),  # wkv
    (8192, 1280): ("cudnn", -1),  # wq_b (rank rows)
    (5120, 2048): ("cutlass", 2),  # wo_b (rank cols)
}
# every other (M, N, K), the index Q-B [4096, 1280] included: CUTLASS with the M = 64 column's fastest tactic (its
# default -1 is up to 3x slower there)
MIDM_OTHER: dict[tuple, tuple] = {(1280, 5120): ("cutlass", 0), (512, 5120): ("cutlass", -1)}
MIDM_OTHER_DEFAULT = ("cutlass", 1)
_MID_CLASS = {"cudnn": "CudnnMmMxfp8GemmRunner", "cutlass": "CutlassMxfp8GemmRunner"}
# position of the workspace in mm_mxfp8's runner inputs [a, b, a_scale, b_scale, out_dtype, out, workspace]
_WS_INPUT = 6


def midm_arm(m: int, n: int, k: int) -> tuple:
    """(backend, tactic) for 32 < m <= MIDM_GRAPH_M: the table's arm at the M = 128 graph size, else CUTLASS at
    MIDM_OTHER's tactic."""
    if m == MIDM_GRAPH_M and (n, k) in MIDM_TABLE:
        return MIDM_TABLE[(n, k)]
    return MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT)


def _signature(xq, xs, w8, ws) -> tuple:
    """The operands' device, dtypes, shapes and strides: what a resolved runner and tactic depend on."""
    return (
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
    """One flashinfer.mm_mxfp8 call recording AutoTuner.choose_one's (runners, inputs), with the tuner's tuning mode
    off for the call (the runners are observed, not profiled); None when unavailable."""
    import flashinfer
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    seen = []
    patched = "choose_one" in tuner.__dict__
    orig = tuner.choose_one
    tuning = tuner.is_tuning_mode

    def observe(*args, **kwargs):
        res = orig(*args, **kwargs)
        seen.append((kwargs.get("runners"), kwargs.get("inputs")))
        return res

    tuner.choose_one = observe
    tuner.is_tuning_mode = False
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
        tuner.is_tuning_mode = tuning
        if patched:
            tuner.choose_one = orig
        else:
            del tuner.choose_one
    return seen[0] if seen else None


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
        shared_ws = inputs[_WS_INPUT]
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


def _fallback_arm(arm, n: int, k: int):
    """The CUTLASS arm tried when ``arm`` cannot be resolved (cuDNN missing)."""
    if arm[0] == "cutlass":
        return None
    return MIDM_OTHER.get((n, k), MIDM_OTHER_DEFAULT)


# operand signature -> (runner, tactic, own ws bytes, shared ws), or None: no arm can run it here
_SERVED: dict[tuple, tuple | None] = {}


def mm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w8: torch.Tensor,
    ws: torch.Tensor,
):
    """xq [M, K] E4M3 @ w8 [N, K]^T (swizzled 1x32 scales) -> BF16 [M, N] on midm_arm(M, N, K) (32 < M <= 128), or
    on its CUTLASS fallback where that arm cannot run; None when no arm can run this operand signature with the
    installed FlashInfer. A signature is resolved on its first call, which must be eager."""
    m, k = xq.shape
    n = w8.shape[0]
    skey = _signature(xq, xs, w8, ws)
    if skey not in _SERVED:
        assert not torch.cuda.is_current_stream_capturing(), (
            f"the MXFP8 arm of M={m} N={n} K={k} is resolved on its first (eager) call, before any CUDA graph capture"
        )
        arm = midm_arm(m, n, k)
        hit = None
        for cand in (arm, _fallback_arm(arm, n, k)):
            if cand is not None:
                hit = _resolve(cand, xq, xs, w8, ws)
                if hit is not None:
                    break
        if hit is None:
            logger.warning(f"no FlashInfer mm_mxfp8 arm runs M={m} N={n} K={k} here")
        _SERVED[skey] = hit
    hit = _SERVED[skey]
    if hit is None:
        return None
    runner, tactic, ws_bytes, shared_ws = hit
    out = torch.empty((m, n), device=xq.device, dtype=torch.bfloat16)
    wsp = torch.empty(ws_bytes, device=xq.device, dtype=torch.uint8) if ws_bytes else shared_ws
    # the runner's inputs in mm_mxfp8's order (workspace at _WS_INPUT)
    runner.forward([xq, w8.t(), xs, ws, torch.bfloat16, out, wsp], tactic=tactic)
    return out
