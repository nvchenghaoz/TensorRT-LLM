# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every switch of the Praxis-1 target's optimized paths, declared once with a neutral default.

Each ``PRAXIS_*`` switch selects a faster path whose outputs are bitwise those of the path it replaces
(each comment names the proof); off, the target runs the composition below it. The defaults are off;
a tuning profile (``tuning/<profile>.py``: module-level UPPER_CASE assignments measured on one GPU)
sets them, and the pipeline applies the profile that matches its GPU before the model is built
(``praxis1/pipeline.py``). The values are this module's globals, read at use time
(``settings.NAME``), so tests may flip them directly (save with :func:`snapshot`, restore with
:func:`apply`). :func:`apply` sets only declared names; a module may :func:`declare` its own switches
at import.

The ideas, branches, jobs and coach notes named below are those of the cz-inference-engine
optimization run the paths come from (czeo-praxis, 2026-12-15).
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

# Torch CPU intra-op threads of the serving process (torch.set_num_threads when the pipeline is
# built, capped at the process's CPU affinity). 0: torch's own default (one per CPU of the affinity).
CPU_THREADS = 0

_DECLARED: dict[str, str] = {"CPU_THREADS": __name__}


def declare(name: str, default: Any, owner: str = __name__) -> None:
    """A switch: stored here, settable by a profile. Declaring the same name again keeps its value."""
    if not name.isupper():
        raise ValueError(f"setting {name!r}: names are UPPER_CASE")
    prev = _DECLARED.get(name)
    if prev is not None and prev != owner:
        raise ValueError(f"setting {name!r} already declared by {prev}")
    if prev is None:
        _DECLARED[name] = owner
        globals()[name] = default


def declared() -> dict[str, str]:
    return dict(_DECLARED)


def apply(values: dict[str, Any]) -> None:
    """Sets declared switches; an undeclared name raises (a typo never passes silently)."""
    unknown = sorted(k for k in values if k not in _DECLARED)
    if unknown:
        raise KeyError(f"unknown settings {unknown}; declared: {sorted(_DECLARED)}")
    mod = sys.modules[__name__]
    for k, v in values.items():
        setattr(mod, k, v)


def snapshot() -> dict[str, Any]:
    """Current values of every declared switch (tests: save, flip, restore with :func:`apply`)."""
    mod = sys.modules[__name__]
    return {k: getattr(mod, k) for k in _DECLARED}


def load_profile(name: str) -> dict[str, Any]:
    """The UPPER_CASE module-level values of ``tuning/<name>.py``."""
    package = __name__.rsplit(".", 2)[0]
    mod = importlib.import_module(f"{package}.tuning.{name}")
    return {k: v for k, v in vars(mod).items() if k.isupper() and not k.startswith("_")}


def apply_profile(name: str) -> None:
    """Applies ``tuning/<name>.py``. Import the modules that declare their own switches first."""
    apply(load_profile(name))


# The encoder tower's routed fc1 banks also as a lossless 12-bit copy derived at attach (kernels/moe_enc.py,
# csrc/moe_gemm_enc.cu; idea 123, coach note 1819): every copy is proven bitwise equal to its bank at attach
# (fail closed to the bf16 bank), and praxis.moe_experts "cuda" reads it for T in PRAXIS_MOE_ENCODED_T.
# Outputs bitwise main's. Off by default (nothing allocated, main's launches); the served profile sets it.
declare("PRAXIS_MOE_ENCODED_BANKS", False)
# inclusive T ranges where the encoded fc1 is used
declare("PRAXIS_MOE_ENCODED_T", ((0, 1 << 30),))
# at most this many encoder MoE layers are encoded (the first ones in tower order)
declare("PRAXIS_MOE_ENCODED_LAYERS", 12)
# memory gate, decided once before any copy is made: the layer count is min(PRAXIS_MOE_ENCODED_LAYERS,
# floor((free - reserve) / one copy)), so the GPU keeps this much free (the server's own peak plus headroom);
# the layers beyond it stay on the bf16 bank. The count is logged at attach. Either count gives the same bits.
declare("PRAXIS_MOE_ENCODED_RESERVE_GB", 14.0)

# The fused VAE's held causal-conv input buffers as rings of this many passes (kernels/vae_fused.py
# _held_input; idea 128): a conv whose passes chain at one shape reads each pass's input as a window of its
# ring, so the previous pass's last two frames are not moved to the front each pass (one move per k passes).
# The same bytes at every conv input. 0 / 1: main's held buffers (no ring). Rings are allocated at the first
# chained pass (the model's warmup), at most PRAXIS_VAE_RING_MAX_MIB each (0: no cap; fewer passes per ring
# where the cap binds, none below 2).
declare("PRAXIS_VAE_RING", 0)
declare("PRAXIS_VAE_RING_MAX_MIB", 0.0)

# Run a guided denoise step's guided and unguided passes as one batch through the DiT towers
# (PraxisTransformer.forward_pair, read per call by PraxisModel): the same velocities, and each MoE
# layer reads its expert banks once per step. Off by default; the served profile sets it.
declare("PRAXIS_BATCH_GUIDANCE", False)
# Within that batch, run the decoder tower's passes (one input, one window, two conditionings) as one
# [2, N, C] batch: its dense GEMMs, norms and adds once over both passes' rows (components.layers
# Transformer._forward_batched); attention, router and shared expert stay per pass. Bitwise the same
# velocities. Off by default; the served profile sets it.
declare("PRAXIS_DECODER_ROW_BATCH", False)
# ... only when each pass has at most this many decoder rows (a shape known on the host; 0: no limit).
# Above it (the later / video call's 8740 rows) the [2, N, C] intermediates spill L2 and the per-pass
# composition is as fast, so those calls keep main's composition.
declare("PRAXIS_DECODER_ROW_BATCH_MAX_ROWS", 0)
# Idea 232 (components.backbone DecoderTower._live_many, read per call): when the decoder's live window is
# exactly half the noised span (2 chunks, dead == live rows) and a guided pair runs, the pair's live rows
# stacked [guided | unguided] are exactly the whole span's row count, so the output projection (norm +
# GEMM) runs ONCE at main's M instead of twice on zero-padded buffers. Engages only for a geometry proven
# bitwise at model warmup (DecoderTower.prove_pair_outproj, real weights); else main's code. Off by
# default; the served profile sets it.
declare("PRAXIS_DECODER_PAIR_OUTPROJ", False)
# Which of the lockstep path's residual-stream fusions that batch runs (components.layers
# Transformer._forward_batched: "entry0", "entry", "defer", "attn_add", "moe_skip"); each is bitwise the
# composition, so the choice is speed only. Empty by default (main's composition); the profile sets it.
declare("PRAXIS_DECODER_BATCHED_FUSIONS", ())
# Which encoder window classes praxis.window_attention / praxis.window_attention_rows "fa2" run on the
# stream-K kernel (kernels/window_sk.py, idea 99) instead of FlashInfer FA2: "first" (no clean frames),
# "later" (clean frames). The same math in another order (reordered); the whole window's noised rows run
# exactly the rows op's launch, so the row cache stays bitwise. Empty by default (main's FA2); read per
# call.
declare("PRAXIS_WINDOW_SK", ())
# Idea 182: GatedAttention's attention + gate merge as praxis.window_attention(_rows)(_many)_gated, whose served
# impl gates the stream-K windows' bf16 stores with the sigmoid gate (kernels/window_sk.py gates, window_sk.cu
# gate_chunk) and writes the merged token-major buffer out_proj reads: bitwise praxis.attn_gate_merge "triton"
# of the ungated output, one launch and one read + write of the output fewer per pass-block. Other windows run
# main's two ops. Off by default (main's composition); the served profile sets it. Read per call.
declare("PRAXIS_SK_GATE_EPILOGUE", False)
# Idea 158 (c): GatedAttention.forward_live passes the un-copied q row view and the whole k / v as projected to
# praxis.window_attention_rows_gated when its stream-K gated store serves them (sk_rows_gate_serves on the
# views; the kernel takes any token / head strides), instead of q / k / v .contiguous() copies: the same
# values, so the same bits. Off by default (main's copies); the served profile sets it. Read per call.
declare("PRAXIS_ROW_CACHE_BY_REF", False)
# Idea 218: a stream-K encoder window of one noised chunk plus global / clean rows (first and live later
# windows) as ONE launch whose grid concatenates the chunk launch's and the rest launch's own schedules
# (kernels/window_sk.py schedule_concat), so the rest's tiles fill the chunk wave's idle slots. Every piece and
# merge is the two launches': bitwise. The window classes it serves ("first", "later", as PRAXIS_WINDOW_SK);
# empty (default): landing 96's two launches everywhere. Read per call.
declare("PRAXIS_SK_ONE_LAUNCH", ())
# On a call without return_video, the last denoise step skips the work nothing the call returns reads
# (PraxisModel.run -> sample_window_joint(need_video=False)): both passes' decoder towers, and the
# unguided pass unless its actions are guided (cfg_scale != 1). Commands bitwise the same; video calls
# and traces run every pass. Off by default (main's path); the served profile sets it.
declare("PRAXIS_SKIP_DEAD_VIDEO", False)
# The encoder tower's guided + unguided pair (Transformer.forward_many with 2 sequences, unmodulated
# stack): 1 runs pass 1's whole attention half (ln_in, q/k/v/gate GEMMs, qk_rope_norm, window
# attention, gate merge, out_proj) on a side stream beside pass 0's; 2 also a dense block's
# feed-forward. The same ops on the same inputs per stream: bitwise. 0 (default): main's composition
# (only the attention op on the side stream, praxis.window_attention_many "streams"). Read per call.
declare("PRAXIS_PAIR_STREAMS", 0)
# Run the action expert of a DiT forward on a side stream beside the decoder tower (it reads only the encoder's
# taps; components.transformer expert_stream): the same kernels on the same inputs, joined before the velocities
# return; with no decoder in the forward it stays on the current stream. Read per call; the environment
# variable PRAXIS_EXPERT_STREAM (0 / 1), when set, overrides it.
declare("PRAXIS_EXPERT_STREAM", False)
# Within that batch, keep each pass's encoder rows outside the noised rows (globals and clean frames,
# which carry no timestep and read no noised row) from a call's first denoise step, and run its later
# steps' encoder over the noised rows only (components.layers.RowCache): an exact memo per call and
# pass (coach notes 1368(2), 1495(C)), the same velocities bitwise. With PRAXIS_SKIP_DEAD_VIDEO the
# guided-only last step reads the guided pass's cache, and the unguided pass keeps one only when a
# later step runs it. Off by default; the served profile sets it.
declare("PRAXIS_ENCODER_ROW_CACHE", False)
# L2 policy of the CUDA MoE grouped GEMMs (kernels/moe_cuda.py, csrc/moe_gemm.cu L2_* bits): a table of
# (lo, hi, fc1 bits, fc2 bits) per inclusive T range. Cache hints, CTA order and discarding dead lines only:
# bitwise the same outputs. Empty (default): bits 0, main's kernels and launches; the served profile sets it.
declare("PRAXIS_MOE_L2_POLICY", ())
# L2 hints of the encoded fc1 (kernels/moe_enc.py l2_hint, csrc/moe_gemm_enc.cu HINT; idea 233): (lo, hi)
# inclusive T rows where the x gathers and act stores carry evict_last (moe_gemm.cu's fc1 bits 20). Cache
# hints only: bitwise the same outputs. Empty (default): main's kernel and launches.
declare("PRAXIS_MOE_ENC_L2", ())
# fc2 launched with PDL behind an EARLY fc1 (kernels/moe_cuda.py, csrc/moe_gemm.cu / moe_gemm_enc.cu EARLY;
# idea 149): fc1 triggers at entry and releases a per-tile ready counter after its act stores, fc2's tiles
# wait on it, so fc2 fills the SMs fc1's last wave frees. A table of (lo, hi, join) per inclusive T range;
# join "fc2": the shared expert's join (residual_ready) waited on between fc1 and fc2 (main's place),
# "fc1": before fc1. Scheduling only: bitwise the same outputs. Also needs kernels/pdl.enabled("moe_fc2")
# (PRAXIS_PDL / PRAXIS_PDL_OFF). Empty (default): main's launches and kernels; the served profile sets it.
declare("PRAXIS_MOE_FC2_EARLY", ())
# The fused router's partial-kernel tile (ops/moe.py partial2_config; idea 234): a table of (rows_lo, rows_hi,
# nsplit, config) of ext.partials2 tiles by the routed row count (inclusive) and split count. Every tile gives
# route_partial's bits (the same per-logit FMA chain; only which CTA computes which logits changes): bitwise
# the same outputs. Empty (default) or no matching row: main's rule (4 at <= 9 splits, else 2). Host-only.
declare("PRAXIS_ROUTE_P2_TILES", ())
# praxis.dense_linear / praxis.dense_matmul "lt_pinned" (ops/dense_linear.py): the DiT's dense GEMMs through
# cuBLASLt with an algorithm pinned per served shape at model warmup, only where its output is torch.equal
# to the reference's (F.linear / x @ w) and faster; every other shape runs the reference. Bitwise the same
# outputs. Off by default (the reference GEMMs); the served profile sets it. Read per call.
declare("PRAXIS_LT_PINNED", False)
# Idea 230 (ops/dense_linear.py tune_span; needs PRAXIS_LT_PINNED): at warmup, also prove and pin the dense GEMM
# keys at the encoder windows' prompt-length variants (M + 1 .. M + ROWS_TEXT_SPAN - 1 rows, the same proof as
# tune: torch.equal to the reference on three seeded sets, faster by PIN_MARGIN), so a served prompt longer than
# the warmup's keeps its pins. Bitwise the same outputs. Off by default; the served profile sets it. Read at warmup.
declare("PRAXIS_LT_TEXT_SPAN", False)
# Idea 176 (ops/dense_linear.py rows_linear; needs PRAXIS_LT_PINNED): the encoder's row-cache / live-window
# GEMMs (step 2's k / v / gate of the span rows, step 1's live-window gate) at the rows' own count with a
# cuBLASLt algorithm proven at warmup torch.equal to main's padded whole-window GEMM narrowed to the rows;
# shapes without a pin run main's padded path. Bitwise the same outputs. Off by default; the served profile
# sets it. Read per call.
declare("PRAXIS_ROWS_GEMM_PINNED", False)
# Idea 227 (ops/dense_linear.py tune_rows; needs PRAXIS_ROWS_GEMM_PINNED): a row pin also counts the copy its
# caller's padded path makes (RowCache.whole / linear_at_rows write the R rows into the [1, M_whole, K] buffer):
# a proven-exact pin is kept when it beats the padded GEMM plus a third of that copy (timed at warmup; one copy
# serves up to three row GEMMs: k, v, gate), not the GEMM alone.
# The same proof (torch.equal to main's padded GEMM narrowed); only which proven pins are kept changes, so the
# outputs are bitwise main's. Off by default (main's criterion); the served profile sets it. Read at warmup.
declare("PRAXIS_ROWS_PIN_COPY_CREDIT", False)
# Idea 210 (ops/dense_linear.py adaln_concat; needs PRAXIS_LT_PINNED): the action expert's 32 AdaLN projections
# per forward (adaln_attn.proj / adaln_mlp.proj of its 16 blocks, all on the same silu(cond)) as one GEMM over
# their concatenated weight [32 * 1024, 1024] + bias (derived at attach, 64 MiB; holder layout unchanged), with a
# cuBLASLt algorithm proven at warmup to give every block's 1024 columns torch.equal to that block's own F.linear;
# each block's AdaLN norm reads its strided slice in place. Shapes without a proven, faster pin run main's
# per-block Linear. Bitwise the same outputs. Off by default; the served profile sets it. Read per call.
declare("PRAXIS_EXPERT_ADALN_BATCHED", False)
# Idea 210 (kernels/rms_norm.py _TAP_TUNED): praxis.tap_norm_frames launched one row per program on 2 warps
# instead of main's rows-per-program from the geometry on 4; each row's reduction tree is unchanged, so the
# bits are main's. Off by default (main's launch); the served profile sets it. Read per call.
declare("PRAXIS_EXPERT_NORM_TUNING", False)
# Idea 148 (stage B; coach note 1351, idea 68): in a window of K > 1 chunks (later and video calls) the
# encoder runs the live window [global | noised chunk K-1 | clean] (components.backbone EncoderTower
# _dead_frames): the noised copies of chunks 0..K-2 are read only by themselves and by the action expert's
# queries of those chunks, and no returned output reads either. Every live row gets the whole window's bits
# (the same keys in the same order, the row-count GEMMs and the router's split at the whole window's count);
# the expert reads zero kv rows in place of the dead ones. Composes with the row cache (step 2's span is the
# last chunk's noised rows). Off by default (main's whole window); the served profile sets it. Read per call.
declare("PRAXIS_ENCODER_LIVE_ROWS", False)
# Idea 216 (components/action_expert.py _blocks_live_kv; needs PRAXIS_ROWS_GEMM_PINNED): with the encoder's live
# window the action expert's kv source rows of the dead noised copy are zero, so the tap norm, tap_proj and every
# cross block's to_kv run on the live rows only (each GEMM with a warmup-proven pin torch.equal to main's
# whole-count GEMM narrowed to its rows) and the to_kv output's dead rows are one memset of main's +0.0. Without
# every pin, main's path. Bitwise the same outputs. Off by default; the served profile sets it. Read per call.
declare("PRAXIS_EXPERT_LIVE_KV", False)
# Idea 212 (coach note 3373, dead-row elimination): in a guided step's unguided pass whose action expert does not
# run (DROID: action guidance 1.0), nothing reads the encoder's last block output outside the noised rows (the
# decoder conditioning reads only those; its tap feeds only the expert), so that block runs its queries, gate,
# out_proj, residual, ln_out and MoE on the noised rows only (components.backbone EncoderTower._last_block_live);
# k / v stay the whole window's. Every kept row gets the whole window's bits (window_attention_rows, the router
# at the whole window's split, as in the row-cached step). Off by default (main's whole block); the served
# profile sets it. Read per call.
declare("PRAXIS_ENCODER_LAST_BLOCK_LIVE", False)
# Idea 170 (stage A; coach note 1351, idea 68): in a window of K > 1 chunks (later and video calls) the decoder
# tower runs only [registers | noised chunk K-1] (components.backbone DecoderTower._dead_frames): under the
# decoder's window mask no register or chunk K-1 query reads a key of chunks 0..K-2, and nothing the call returns
# reads those chunks' video velocity (the sampler serves only the last chunk's latent; the encoder's live rows,
# the action expert and the returned video never read them), which comes back as zeros. Every live row gets the
# whole window's bits (its whole-window rotary positions, the gate GEMM and the router's split at the whole
# window's row count, the output projection at the whole noised span). Off by default (main's whole window);
# the served profile sets it. Read per call.
declare("PRAXIS_SKIP_DEAD_CONTEXT", False)
# praxis.vae_encode "fused" as a CUDA graph replay at the served encode shapes whose frame count is listed
# (kernels/vae_fused.py build_encode_graphs): each captured at warmup after the eager calls decided every
# guard, kept only if its replays are torch.equal with the eager body (fail closed, logged); read per call.
# Empty by default (main's eager path, nothing captured); the served profile sets it.
declare("PRAXIS_VAE_ENC_GRAPH", ())
# praxis.vae_encode "fused" in a clip with chunks after the first frame (later / video calls): the first frame
# runs alone only through down block 2, then joins the chunks' batched pass (down block 3, mid, head at 14x52)
# as a 1-frame chunk 0 (kernels/vae_fused.py ENC_FOLD_FROM, idea 177): the same input windows, each conv and
# per-frame op kept at main's per-chunk bits (torch.equal latents). Off by default (main's 1-frame first-frame
# pass); read per call.
declare("PRAXIS_VAE_ENC_FOLD", False)
# Idea 143: the fused VAE's small-M batched convs (decoder pass A at 14x52, the encoder's folded 14x52 tail) on a
# fixed cudnn config per shape (kernels/vae_fused.py _PIN_SMALLM: main's K walk, a larger CTA tile), each kept per
# conv and shape only where its first sight is torch.equal with the per-chunk convs. Off by default (main's pinned
# per-chunk pick); read at the first sight (the model's warmup); the served profile sets it.
declare("PRAXIS_VAE_PIN_SMALLM", False)
# Idea 178: the fused VAE's zero-cache 1-frame convs (a pass's first frame) whose 1-tap forms are not bitwise main's
# 3-tap conv there run the 1-tap problem on a fixed cudnn config with main's serial split-K walk (kernels/vae_fused.py
# _PIN_TAP1), kept per conv and shape only where its first sight is torch.equal with main's conv (the real buffer and
# a seeded probe). Off by default (main's 3-tap conv); read at the first sight (the model's warmup).
declare("PRAXIS_VAE_PIN_TAP1", False)
# Which cached FlashInfer FA2 encoder plans (ops.window_attention: "rows" = _fa2_rows_plan, "whole" =
# _fa2_plan) dispatch their work tiles interleaved heavy / light (most keys, fewest keys, ...) instead of
# FlashInfer's request order: one permutation of the plan's request / qo-tile / kv-tile index arrays at
# plan time, so each CTA computes the same tile with the same instructions (bitwise). Only plans whose
# tiles differ in key count are permuted. Read at plan time (part of the plan cache key). Empty by
# default (main's order); the served profile sets it.
declare("PRAXIS_FA2_TILE_ORDER", ())
# The rig's command decode after the last kernel of a call over all rows at once (policy.geometry
# action_rows_batched / rot6d_to_matrix_rows, rig_droid.rel10_to_wire_batched, request.commands_to_actions):
# the same per-element operations, dot kernel and per-row 3 x 3 GEMMs, so the same commands and actions bit
# for bit. Off by default (main's per-row loops, kept as the oracle); the served profile sets it. Read per call.
declare("PRAXIS_BATCHED_COMMANDS", False)
# The VAE decoder's residual-block conv2 at up blocks 2-3 as one CUTLASS kernel (kernels/vae_cutlass.py: K tile 64,
# cudnn's k16 chain there, with the bias + residual + NCDHW store in its epilogue) instead of cudnn + the NCDHW copy;
# each conv keeps it per shape only where its first sight shows it torch.equal with main's path. Off by default;
# the served profile sets it.
declare("PRAXIS_VAE_CUTLASS_CONV", False)
# Idea 193: in each latent's decoder pass, the up blocks from PRAXIS_VAE_DEC_SUBPASS_FROM on and the head run as
# sub-passes of PRAXIS_VAE_DEC_SUBPASS frames each (kernels/vae_fused.py _decoder; 0: main's one pass per latent),
# each conv continuing its causal cache, so keep_last's dead-work skip works per sub-pass. Kept per decode shape only
# where its first sight (the model's warmup) shows the whole decode torch.equal with main's on the input and a
# seeded probe (fail closed, logged). Off by default; read per call.
declare("PRAXIS_VAE_DEC_SUBPASS", 0)
# Idea 228 (branch 153's fold): the CUTLASS conv2's epilogue forms a 1x1x1 shortcut residual's bias add as it loads
# (kernels/vae_fused.py _cutlass_rb), kept per conv and buffer key where its first sight is torch.equal with the
# materialize + CUTLASS path. Off by default; read per call.
declare("PRAXIS_VAE_CUTLASS_RB", False)
declare("PRAXIS_VAE_DEC_SUBPASS_FROM", 2)
# the first resnet of block PRAXIS_VAE_DEC_SUBPASS_FROM the sub-passes start at (its earlier resnets run whole)
declare("PRAXIS_VAE_DEC_SUBPASS_RES", 0)
# Idea 144, the head of a call before its encode is queued (policy.rig_droid, policy.episode, policy.stream);
# each switch is the same bytes, rows and commands as main's path, off by default (main's path), read per
# call; the served profile sets them.
# A later call queues its encode before the executed pose rows go to the model frame (the stream takes the
# converted rows before any read), and the current pose converts on its first read when no joints ride the
# observation (nothing checks it then). The rows are still checked before the encode.
declare("PRAXIS_DEFER_POSES", False)
# A later call's executed canvas, for channels-innermost tiles (the fit path's views of the HWC frames, or a
# resize's channels-last output), is built on the GPU: the HWC bytes go through pinned staging to the device
# and are permuted there into the [1, 3, T, H, 2W] canvas, byte for byte the CPU canvas; other tiles (and the
# current frame's canvas) keep the CPU canvas.
declare("PRAXIS_GPU_CANVAS", False)
# Idea 198: the fused VAE's single-pass conv input (kernels/vae_single_pass.py) on its V2 tiling at the shapes in
# _V2_TABLE (w-contiguous norm inputs only): the same per-pixel math in the same order, more bytes in flight; still
# behind each shape's first-sight torch.equal guard (vae_fused._NORM_CHECKED). Off by default (v1 tiles); read per
# launch; the served profile sets it.
declare("PRAXIS_VAE_NORM_V2", False)

# The encoder's downsample2d (down block 0) input: one Triton gather writes ZeroPad2d((0,1,0,1)) of the resblock
# output straight to a channels-last buffer for the stride-2 Conv2d (kernels/vae_dsgather.py, vae_fused._ds_gather),
# kept per input key only where its first sight is torch.equal with main's module. Off by default (main's code);
# read per call; the served profile sets it.
declare("PRAXIS_VAE_DS_GATHER", False)
