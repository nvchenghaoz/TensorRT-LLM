# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 DROID on one RTX PRO 6000 Blackwell (SM120): measured settings.

Measured in the cz-inference-engine optimization run (czeo-praxis, 2026-12-15); the paths and jobs named
below are that run's. The pipeline applies this profile on SM120 / SM121 (runtime/settings.py).

PRAXIS_MOE_TACTICS (ops/moe.py): FlashInfer 0.7.3 CUTLASS fused MoE, BF16, 128 experts,
top 8, C 3072, H 1280, deterministic finalize. Tactic indices are FlashInfer's absolute profile_ids
(gemm1 0..8, gemm2 9..17; 8 and 17 report zero occupancy, 5 and 7 fail at these shapes). Served T
(capture, experiments/czeo/moe_capture.py): first call encoder 1279/1280, decoder 4372; later call
encoder 3463/3464, decoder 8740. Sweep (experiments/czeo/moe_tactics.py, jobs 17 and 21; synthetic
seeded banks, captured routing, 6 layers per T, median of 30), ms per MoE layer, default -> pinned:
  T 1279/1280:  1.94 -> 1.68  [4,16]   ([6,16] 1.72)
  T 3463/3464:  4.20 -> 3.08  [6,16]   ([4,16] 3.14)
  T 4372:       4.99 -> 3.48  [6,16]
  T 8740:       9.72 -> 6.35  [6,16]
  uniform random routing at 1280 / 3464 / 8740: 2.43 / 4.05 / 9.88 -> 2.35 / 3.07 / 6.42
Every tactic's output is bitwise equal to the default's (same K order; no split-K).
Refresh after a FlashInfer upgrade (the table only applies on the version it names) or when the
served T changes (e.g. batched CFG passes).

CPU_THREADS (backbone.pipeline_server, torch.set_num_threads): the host work of a call (camera tiling
of observe / executed, the canvas and noise staging) runs torch CPU ops whose OpenMP regions wait for
their slowest thread; with torch's default (56, the job's affinity) on a shared node (load ~30) they
dominate. experiments/czeo/cpu_threads.py (job 360), median ms per later call, k = 56 / 16 / 8 / 4 / 1:
  234x416 views, observe + executed(24) + canvas H2D:  48.7 / 1.4 / 1.7 / 2.3 / 6.0
  180x320 views (DROID items, antialiased upsample):   223  / 19.7 / 28.5 / 48 / 148
  noise seeded_normal + pin + H2D (later):            6.0 / 1.2 / 1.2 / 1.2 / 1.2
Canvases and seeded noise are bitwise equal at every k. 8: within 0.3 ms of 16 on the served views,
fewer threads to be descheduled under node load.
"""

# PRAXIS_BATCH_GUIDANCE (__init__.py): a guided denoise step's guided and unguided pass
# run as one batch through the DiT towers (per-sequence attention and dense GEMMs, one routed-experts
# call over both passes' tokens, so each MoE layer reads its 3 GB of expert banks once per step).
# Velocities bitwise equal to the passes in sequence (check_praxis cases a and b; czeo/moe/5
# batch_guidance.py). Batched T through the served "triton" praxis.moe_experts (kernels/moe_triton.py
# DEFAULT_CONFIGS): first call encoder ~2559 (the T <= 6144 config, as its passes), decoder 8744; later
# call encoder ~6927, decoder 17480 (the T > 6144 config). Both configs run the same k16 MMA chain
# over K (no split-K), so a row's output does not depend on the config: bitwise equal. The served impl is
# now "cuda" (csrc/moe_gemm.cu: the same k16 chain and epilogues as CUDA mma.sync GEMMs, 128 x 256 tiles,
# mixed-M tail tiles; main's Triton finalize with residual and skip), bitwise equal to "triton" at every T
# (check_praxis case a).
PRAXIS_BATCH_GUIDANCE = True

# PRAXIS_DECODER_ROW_BATCH (__init__.py): the decoder pair as one [2, N, C] batch. Stage 0
# (experiments/czeo/rowbatch_stage0.py, job 615): at M = 2 x 4372 / 2 x 8740 the q, k / v, out (+bias),
# dense SwiGLU, down and packed-modulator GEMMs are per-row torch.equal to the per-pass GEMMs and faster
# (decoder GEMM + norm / rope / gate-merge sum ~ -3.6 ms first, -4.8 ms later per call); the 24-wide gate
# GEMM is not bitwise at 17480 rows and stays per pass; attention stays per pass on [b:b+1] views.
PRAXIS_DECODER_ROW_BATCH = True
# Only up to 6144 decoder rows per pass: the first call's 4372 (decoder pair 58.10 -> 57.15 ms in
# process, job 699); the later / video call's 8740 rows keep main's per-pass composition (no gain
# beyond noise there, evaluator ruling on branch 41).
PRAXIS_DECODER_ROW_BATCH_MAX_ROWS = 6144
# PRAXIS_DECODER_PAIR_OUTPROJ (idea 232): the live decoder pair's output projection as one norm + GEMM at the
# whole span's M (8736 = 2 x 4368 live rows) instead of two zero-padded whole-M calls. Stage 0
# (experiments/czeo/dec_pair_outproj/stage0.py, job 2693): torch.equal on both passes (3 seeds + special
# values), the same nvjet_sm120_tst_mma_64x64x64 kernel, 0.229 -> 0.157 ms per pair. Proven per geometry at
# warmup with the real weights (fail closed).
PRAXIS_DECODER_PAIR_OUTPROJ = True
# PRAXIS_DECODER_BATCHED_FUSIONS (idea 119, components/layers.py batched_fusions): the lockstep path's
# residual-stream fusions in that batch, per variant and rows per pass, kept where measured faster (every
# variant is bitwise the composition). experiments/czeo/batched_fusions_pair.py (job 1267; real decoder
# weights, the pair alternating in one process, ms per pair forward vs main's composition):
#   2 x 4372: moe_skip -0.12; entry0 +0.05, entry +0.17, entry+defer +0.11, attn_add +0.22, all +0.10
#   2 x 8740 (not served batched): moe_skip -0.74, attn_add -0.35, entry+defer -0.41, all -1.29
# Op level (batched_fusions_ops.py, job 1257, 2 x 4372): the fused residual-norm kernel loses to the
# composition (entry +0.020, entry0 +0.040, entry+add +0.029, attn_add +0.016 ms); the finalize skip
# wins (-0.021 ms per MoE block).
# Re-swept with the CUDA residual-norm kernel (branch 108, kernels/row_norm.py; batched_fusions_pair.py --rows8740,
# job 1781, ms per pair forward vs the composition, which now also runs the CUDA block_rms_norm):
#   2 x 4372: moe_skip +0.04, entry0 +0.08, entry +0.09, entry+defer +0.05, attn_add +0.24, all +0.23 (noise ~0.35)
#   2 x 8740: moe_skip +0.01, attn_add -0.24, entry -0.22, entry+defer -0.36, all -0.64
# No set beats the composition at 4372 beyond noise, so the table stays as it was.
PRAXIS_DECODER_BATCHED_FUSIONS = (
    (6144, ("moe_skip",)),
    (None, ("entry0", "entry", "defer", "attn_add", "moe_skip")),
)

# PRAXIS_ENCODER_ROW_CACHE (__init__.py): step 2's encoder runs only the noised rows of
# each pass (later call 2184 of 3463 / 3472 rows, first call 1092 of 1279 / 1288) over the global and
# clean rows kept from step 1 of the same call and pass. With PRAXIS_SKIP_DEAD_VIDEO a call without video
# keeps only the guided pass's rows (its guided-only last step reads them); with PRAXIS_PAIR_STREAMS each
# pass's cached-rows attention half runs on its own stream. Every op of the rows step is row for row the
# whole window's bits at the served ops, the CUDA praxis.moe_experts included
# (experiments/czeo/rows_count_check.py; k / v / gate run at the whole window's row count); end to end
# cache on == off bitwise (experiments/czeo/static_rows_check.py, experiments/czeo/rows_server_check.py).
PRAXIS_ENCODER_ROW_CACHE = True

# PRAXIS_ENCODER_LIVE_ROWS (__init__.py; idea 148, stage B, coach note 1351): later and video
# calls run the encoder over the live window [global | noised chunk K-1 | clean] (per pass 2371 / 2380 of 3463 /
# 3472 rows in step 1; the row-cached step 2 over the 1092 rows of the last chunk). Pins at the whole window's
# count (experiments/czeo/stageb_gemm_probe.py, job 1696, G 150..270): the attention gate GEMM (step 1),
# k / v / gate (step 2, the row cache's whole-window buffer), the router's split; the output projection at the
# whole noised span. Live rows bitwise the whole window's; the returned commands, rows and video bitwise.
PRAXIS_ENCODER_LIVE_ROWS = True

# PRAXIS_ENCODER_LAST_BLOCK_LIVE (__init__.py; idea 212, coach note 3373): step 1's unguided pass
# (act=False on DROID) runs encoder block 13 on its noised rows only (later 1092 of 2380, first 1092 of 1279);
# its G / C rows' outputs are dead (NaN-poison proof: experiments/czeo/b13_stage0.py). Bitwise.
PRAXIS_ENCODER_LAST_BLOCK_LIVE = True

# PRAXIS_FA2_TILE_ORDER (__init__.py; idea 147): the step-2 rows plans (_fa2_rows_plan) dispatch
# their FA2 work tiles heavy / light interleaved (FlashInfer's grid is (tiles, 1, kv heads); a later call's rows
# plan has per kv head 26 N0 tiles of 1288 keys and 26 N1 tiles of 2380). Bitwise (the same tiles, other
# blockIdx). Stage 0 (experiments/czeo/hf106_stage0.py, jobs 1685 / 1692; ms per launch, alternating in one
# process): later rows 3472/G196 0.231 -> 0.198 (3463/G187 0.230 -> 0.196); heavy-first, light-first and runs
# of 4 gain nothing; the rows pair on two streams 0.367 -> 0.369; first-call rows (uniform tiles) are not
# permuted. The whole-window plans ("whole") stay in FlashInfer's order: no variant gains beyond noise there.
PRAXIS_FA2_TILE_ORDER = ("rows",)

# PRAXIS_SKIP_DEAD_CONTEXT (__init__.py; idea 170, stage A, coach note 1351): later and video calls
# run the decoder over [registers | last chunk] (4372 of 8740 rows per pass; the batched pair at 2 x 4372). Pins at
# the whole window's count (experiments/czeo/stagea_live_rows.py, job 1911): the router's split (route_sizes, 640
# vs the live T's 256: weights DIFF unpinned), the output projection (zero rows in front; DIFF unpinned); the input
# projection runs over the whole window. q / k / v / gate / out_proj, the dense SwiGLU and down, the shared expert,
# the packed modulator rows, the routed experts and the cuDNN attention are equal at the live shapes unpinned
# (single and batched 2 x 4372). Live rows bitwise the whole window's; the returned commands, rows and video bitwise.
PRAXIS_SKIP_DEAD_CONTEXT = True

CPU_THREADS = 8

# PRAXIS_VAE_CUTLASS_CONV (__init__.py; idea 124, kernels/vae_cutlass.py): the VAE decoder's
# residual-block conv2 at up blocks 2-3 (buffers [1,512,6,58,210], [1,256,6,114,418]) as a CUTLASS K64 conv whose
# epilogue adds the bias + residual and stores NCDHW (torch.equal with cudnn + _finish_cl).
# S0 (experiments/czeo/vae_cutlass_s0.py, job 1697): CUTLASS K64 mainloops are bitwise cudnn's at every 3-tap shape
# with a cache, and no faster (89-95% of the 435 TF/s cap either way). The epilogue (vae_cutlass_s0c.py, jobs 1811 /
# 1828), ms per conv2, cudnn + _finish_cl -> fused: up2 1.776 -> 1.756, up3 1.907 -> 1.829 (up1 no gain: not used).
PRAXIS_VAE_CUTLASS_CONV = True

# PRAXIS_VAE_DEC_SUBPASS / _FROM (__init__.py; ideas 193 / 228, kernels/vae_fused.py _decoder_sub):
# up block 3's resnets as two 2-frame sub-passes per latent (each conv continuing its cache), so keep_last's
# dead-work skip drops the dead up3 conv2 halves; the head (norm_out + SiLU + conv_out) still once per latent on
# its 4 frames (_head_parts). Kept per decode shape by its first-sight guard (torch.equal with main's schedule on
# the input and a seeded probe). experiments/czeo/vae_subpass_bench.py: job 2560 torch.equal (float video + uint8,
# real and seeded latents); job 2561 praxis.vae_decode [1,192,12,7,26] keep_last 24, 30 alternating iterations,
# paired median -2.61 ms (p10 -4.33, p90 -0.78), up3 118.3 -> 115.0 ms, head 4.23 -> 4.27 ms.
PRAXIS_VAE_DEC_SUBPASS = 2
PRAXIS_VAE_DEC_SUBPASS_FROM = 3

# PRAXIS_VAE_CUTLASS_RB (__init__.py; idea 228, branch 153's fold re-implemented: kernels/vae_fused.py
# _cutlass_rb, csrc/vae_cutlass_conv.cu conv_ncdhw_rb): up2 / up3 resnet 0's conv2 epilogue forms the 1x1x1
# shortcut's bias add (fp16(g + rb), __fadd_rn) as it loads, no separate materialize pass; kept per (key, 'rb') where
# its first sight is torch.equal with materialize + CUTLASS (job 2599: all 12 keys kept, decodes torch.equal main).
# Job 2602 (30 alternating iterations, one process): rb alone -1.13 ms, with the sub-passes -3.02 ms per decode
# (p10 -5.32, p90 -1.82), copy class 3.87 -> 1.79 ms.
PRAXIS_VAE_CUTLASS_RB = True

# PRAXIS_SKIP_DEAD_VIDEO (__init__.py; idea 62, coach note 1351): on calls without
# return_video the last denoise step runs only the guided encoder (per-pass T: first 1279/1280, later
# 3463/3464) and the action expert; the unguided pass runs there only when cfg_scale != 1 (DROID: 1.0).
# Commands bitwise equal (experiments/czeo/skip_dead_video.py).
PRAXIS_SKIP_DEAD_VIDEO = True

# PRAXIS_PAIR_STREAMS (__init__.py; idea 114): the encoder pair's pass 1 attention half
# (ln_in, q/k/v/gate GEMMs, qk_rope_norm, window attention, gate merge, out_proj) on the side stream.
# Stage 0 (experiments/czeo/pair_half_stage0.py, job 1143; whole encoder core.forward_many replay,
# attached model, bitwise every iteration): ms per encoder pair 0 -> 1 -> 2 (also the dense FFN):
#   first  43.33 -> 41.97 -> 41.91      later  96.78 -> 94.86 -> 94.78      video steps  96.64 / 97.64 -> 94.69 / 95.69 -> 94.79 / 95.73
# Mode 2's dense FFN adds nothing beyond noise (-0.06 .. +0.09 ms), so the profile serves 1. The
# decoder keeps main's composition (no gain at 8740 rows, P14).
PRAXIS_PAIR_STREAMS = 1

# PRAXIS_WINDOW_SK (__init__.py; idea 99): the encoder's windows (first and later call: the
# whole window of step 1 and the noised rows of step 2) on the stream-K kernel (kernels/window_sk.py)
# instead of FlashInfer FA2, whose grids fill 0.55 - 1.8 waves of the 188 SMs. Same math in another order
# (reordered); its error vs an fp64 oracle is at or below FA2's and the reference's
# (experiments/czeo/sk99_check.py). Op timing: experiments/czeo/sk99_pair.py.
PRAXIS_WINDOW_SK = ("first", "later")

# PRAXIS_SK_GATE_EPILOGUE (__init__.py; idea 182): the stream-K windows' stores apply the
# attention gate and write the merged buffer (no praxis.attn_gate_merge launch there); bitwise main's
# composition (experiments/czeo/sk182_stage0.py).
PRAXIS_SK_GATE_EPILOGUE = True

# PRAXIS_ROW_CACHE_BY_REF (__init__.py; idea 158 (c)): the live encoder block's stream-K gated
# rows read q / k / v as projected (views), without the .contiguous() copies; bitwise
# (experiments/czeo/byref158.py).
PRAXIS_ROW_CACHE_BY_REF = True

# PRAXIS_SK_ONE_LAUNCH (__init__.py; idea 218): the first call's stream-K windows [G | N0] run the
# chunk launch and the rest launch as one grid (their own schedules concatenated): bitwise landing 96's two
# launches. Stage 0 (experiments/czeo/sk218_stage0.py, job 2483, median us): first gated pair 152.1 -> 136.0,
# single 88.7 -> 70.3; later live single 182.1 -> 174.0 but the served later PAIR_STREAMS pair 341.2 -> 342.5
# (the two streams already overlap), so later windows keep the two launches.
PRAXIS_SK_ONE_LAUNCH = ("first",)

# PRAXIS_EXPERT_STREAM (__init__.py): the action expert (16 blocks, width 1024, ~100 tokens:
# small latency-bound kernels) on a side stream beside the decoder tower, in forwards that run a decoder;
# bitwise the same velocities (check_praxis case b; experiments/czeo/host29_session.py).
PRAXIS_EXPERT_STREAM = True

# PRAXIS_MOE_SIDE_STREAM (ops/moe.py; idea moe/86): the shared expert on the MoE side stream
# beside the routed experts' prepare + fc1 (fc1 is weight-bound with the tensor pipe partly idle), joined
# before the first kernel that reads it. Bitwise main's outputs (same kernels, same inputs). Re-chosen on
# main with the row-cached step 2 (experiments/czeo/moe_overlap/synced.py --mode table, job 1638; skewed
# routing, off / C / D alternating in one process; us saved per layer-step, C / D): 1092 (rows, guided)
# 35/19; 2184 (rows) 61/39; 2559 46/36; 4368 (rows, both passes) 74/78; 6927 81/71; 8744 75/74; 17480 97/96
# (noise 0.2-1.0%). C is best or tied at every served T.
PRAXIS_MOE_SIDE_STREAM = ((0, None, "C"),)

# PRAXIS_ROUTE_P2_TILES (ops/moe.py partial2_config; idea 234): ext.partials2's tile per served
# (rows, nsplit), (rows_lo, rows_hi, nsplit, cfg); elsewhere main's rule (4 at <= 9 splits, else 2). Every tile
# gives route_partial's bits. Stage 0 (experiments/czeo/route_cfg/tune.py --mode tune, job 2659; CUDA-graph
# replays, 14 configs alternating, 3 rounds, us rule -> table): 1092 rows ks 160 (20 splits) 21.85 -> 19.07;
# 1092 ks 320 (10) 25.39 -> 20.65; 2184 ks 320 38.01 -> 32.48; 4743 / 4751 ks 320 73.42 / 73.28 -> 63.87 / 63.89;
# 8740 / 8744 ks 640 (5) 122.64 / 122.71 -> 120.84 / 120.54 (cfg 7). The rule stays best at 3468-3472 / ks 320,
# 1275-1288, 8744 / ks 256, and within 0.4% at 6927-6935 and 17480.
PRAXIS_ROUTE_P2_TILES = ((1092, 1092, 20, 4), (1092, 1092, 10, 4), (2184, 2184, 10, 4), (4743, 4751, 10, 4),
                         (8740, 8744, 5, 7))

# PRAXIS_MOE_L2_POLICY (__init__.py, kernels/moe_cuda.py; idea 156): the CUDA MoE GEMMs' L2
# policy per T range, (lo, hi, fc1 bits, fc2 bits). fc1 20: act stores and x gathers evict_last; fc2 12: slot
# stores evict_last, act / slot loads evict_normal, each finalized token's slot lines discarded (no write-back
# of dead data); the discard bit runs the fused fc2 + finalize also below FUSED_T. Bitwise the same outputs.
# Stage 0 (experiments/czeo/moe_l2/stage0.py, jobs 1601 / 1615 / 1643, fc1 + fc2 per layer-step vs main,
# skewed / uniform routing): T 1092 -52 / -76 us (vs main's split path), 2188-2567 -63 / -70,
# 4376-4751 -33 / -46, 6935 -43 / -47, 8744 -51 / -50, 17480 -78 / -68; the next GEMM within +2 us.
# The fc1 bits do not reach the encoded fc1 (PRAXIS_MOE_ENCODED_BANKS, T <= 4095): PRAXIS_MOE_ENC_L2 below.
PRAXIS_MOE_L2_POLICY = ((1024, 1 << 30, 20, 12),)

# PRAXIS_MOE_ENC_L2 (__init__.py, kernels/moe_enc.py l2_hint, csrc/moe_gemm_enc.cu HINT; idea
# 233): the encoded fc1's x gathers and act stores evict_last (the bf16 fc1's bits 20), per (lo, hi) T range.
# Cache hints only: bitwise the same outputs; 249 regs, 0 spill bytes with and without. Stage 0
# (experiments/czeo/moe_encl2/pair.py, job 2594: served layer-steps, side stream C, EARLY fc2, on vs off
# alternating, 3 rounds): 12 x T 1092 -113 us (skewed) / -410 us (uniform), 12 x 2567 -31..-41 / -31..-41,
# 12 x 2371 -9..-11, 3 x 3463 -7..-12; 12 x 2184 +1 / -3 (neutral: not gated); first sequence -109..-134 us,
# later -8..-190 us.
PRAXIS_MOE_ENC_L2 = ((1024, 1199), (2300, 4095))

# PRAXIS_MOE_FC2_EARLY (__init__.py, kernels/moe_cuda.py, csrc/moe_gemm.cu / moe_gemm_enc.cu EARLY;
# idea 149): fc2 PDL-launched behind an EARLY fc1, each fc2 tile waiting on its per-tile ready counter, so fc2's
# CTAs fill the SMs fc1's last wave frees (fc1 -> fc2 overlap 70-110 us). Bitwise the same outputs. Stage 0
# (experiments/czeo/moe149/stage0.py, jobs 1863 / 1875; holder banks, skewed routing, side stream C, us per
# layer-step vs main): with the shared expert's join between fc1 and fc2 (main's place) the programmatic edge
# never overlaps (the side-stream shared expert is still running: it fills fc1's tail) and costs 1-34 us; with
# the join before fc1, T 1092 -24, 2184 -24, 2567 -28, 4368 -19 us, but 6935 +14, 8744 +28, 17480 +57 (the lost
# shared-expert overlap). Paired op benchmark (experiments/czeo/moe149/pair.py, jobs 2075 / 2076, 12 layer-steps):
# T 1092 -1.5%, 2184 -0.9%, 2567 -1.0%, but the video step-2 T 4368 only -0.5% (within its noise). So join "fc1"
# on the weight-bound T served with the encoded fc1 (T <= 4095: first 1092 / 2559-2567, later 2184), main's
# launches above (4368 and up).
PRAXIS_MOE_FC2_EARLY = ((0, 4095, "fc1"),)

# PRAXIS_LT_PINNED (ops/dense_linear.py; idea 115): the DiT's dense GEMMs (q / k / v, out_proj
# + bias, dense FFN down and the cuBLAS SwiGLU below 4096 rows, the shared expert's gate|up / down) through
# cuBLASLt with the fastest heuristic algorithm torch.equal to F.linear / x @ w per shape the warmup issues
# (tuned at model.warmup; the guided pass's whole-window rows follow the prompt and keep F.linear). cuBLAS's
# own pick is slower at e.g. out_proj + bias (span 2184: 0.163 -> 0.122 ms), decoder FFN down 8740
# (1.61 -> 1.53), decoder q / out 8740 (experiments/czeo/lt115/stage0.py, job 1612). Every output bitwise
# F.linear's (experiments/czeo/lt115/check.py).
PRAXIS_LT_PINNED = True

# PRAXIS_LT_TEXT_SPAN (ops/dense_linear.py tune_span; idea 230): the dense GEMM pins also proven at
# the encoder windows' prompt-length variants (warmup window M + 1 .. M + 47 rows), so the guided pass at a served
# prompt keeps them. Stage 0 (experiments/czeo/ltspan/stage0.py, job 2514): at policy_bench's prompt 86 GEMMs per
# call missed _PINS (M 1288 first, 2380 later / video); their proven exact pins save 0.37 ms per first call and
# 1.04 ms per later / video call (1.06 / 0.39 at a second prompt, M 2393 / 1301). Bitwise F.linear / x @ w.
PRAXIS_LT_TEXT_SPAN = True

# PRAXIS_ROWS_GEMM_PINNED (ops/dense_linear.py rows_linear; idea 176): the row cache's step-2
# k / v / gate and the live window's step-1 gate at the rows' own count (1092 of 3472 / 1288, 2380 of 3472)
# with a cuBLASLt algorithm proven at warmup torch.equal to main's zero-padded whole-window GEMM narrowed to
# the rows (the warmup's shapes and their prompt-length variants up to dense_linear.ROWS_TEXT_SPAN tokens).
# Stage 0 (experiments/czeo/rows_gemm176/stage0.py, job 1951): k / v 1092-of-3472 0.066 -> 0.032 ms, gate
# 1092-of-3472 0.015 -> 0.010, 2380-of-3472 0.020 -> 0.010, k / v 1092-of-1288 0.037 -> 0.029.
PRAXIS_ROWS_GEMM_PINNED = True

# PRAXIS_ROWS_PIN_COPY_CREDIT (ops/dense_linear.py tune_rows; idea 227): keep a proven-exact row
# pin when it beats the padded GEMM plus a third of the rows' copy into the padded buffer. Stage 0 (experiments/czeo/
# rows_scratch168/stage0.py, job 2540): the first call's step-2 gate (linear 1092 of 1288 / 1279) had 4 exact
# candidates at 0.0074 vs padded 0.0070 ms, unpinned, so RowCache.whole copied 1092 x 3072 rows 14 times per
# first call (0.107 ms device); pinned, whole() never runs (k / v were already pinned).
PRAXIS_ROWS_PIN_COPY_CREDIT = True

# PRAXIS_EXPERT_LIVE_KV (components/action_expert.py _blocks_live_kv; idea 216): later / video
# calls' action expert runs tap norm, tap_proj (2184 of 3276 rows) and every cross to_kv (two row segments of
# KV) on the live kv rows only, with rows_linear pins proven at warmup; the dead rows a memset of main's +0.0.
# Bitwise main's (experiments/czeo/eg_livekv/).
PRAXIS_EXPERT_LIVE_KV = True

# PRAXIS_EXPERT_ADALN_BATCHED (ops/dense_linear.py adaln_concat; idea 210): the action expert's 32
# AdaLN projections per forward as one GEMM [Q, 1024] x [32768, 1024]^T + bias, with a cuBLASLt algorithm proven
# at warmup torch.equal to each block's own F.linear (the per-block kernel's config rebuilt at N = 32768). Stage 0
# (experiments/czeo/eg_expert_gemm/stage0b.py, job 2306): Q 30 163.8 -> 83.6 us, Q 15 157.5 -> 65.0 us per forward.
PRAXIS_EXPERT_ADALN_BATCHED = True

# PRAXIS_EXPERT_NORM_TUNING (kernels/rms_norm.py _TAP_TUNED; idea 210): tap_norm_frames one row per
# program on 2 warps (main: 4 rows, 4 warps); bitwise main's. Stage 0 (experiments/czeo/eg_expert_gemm/stage0c.py,
# job 2322): later live window 11.77 -> 9.47 us, whole window 16.79 -> 11.26, first 6.91 -> 5.58 per launch.
PRAXIS_EXPERT_NORM_TUNING = True

# PRAXIS_BATCHED_COMMANDS (__init__.py; idea 164): the command decode after a call's last
# kernel over all rows at once instead of main's per-row numpy loop; commands, actions and response bytes
# bitwise main's (experiments/czeo/cmd164/sweep.py, session.py).
PRAXIS_BATCHED_COMMANDS = True

# PRAXIS_DEFER_POSES, PRAXIS_GPU_CANVAS (__init__.py; idea 144): the call's head before its encode
# is queued. Stage 0 (experiments/czeo/host144_stage0.py, job 2036; later call, host ms from run entry to the
# encode launch 1.67): executed canvas 0.72 + H2D, executed pose rows to the model frame 0.23, current pose
# 0.15, current canvas 0.32. In-process A/B (experiments/czeo/host144_ab.py, job 2083; later call head): GPU
# canvas -0.79 ms, deferred poses -0.29 ms; a lazy current canvas gained nothing (the thread pool's wake-up
# moves to the next CPU copy) and is not built. Same bytes, rows and commands.
PRAXIS_DEFER_POSES = True
PRAXIS_GPU_CANVAS = True

PRAXIS_MOE_TACTICS = {
    "flashinfer": "0.7.3",
    "by_tokens": (
        (2048, (4, 16)),
        (None, (6, 16)),
    ),
}

# PRAXIS_MOE_ENCODED_BANKS (__init__.py, kernels/moe_enc.py, csrc/moe_gemm_enc.cu; idea 123,
# coach note 1819): the 12 encoder MoE layers' fc1 banks also as a lossless 12-bit copy derived at attach
# (1.40 GiB each, beside the holder's banks; each copy proven bitwise equal to its bank at attach, fail
# closed), read by praxis.moe_experts "cuda" at the weight-bound T. Outputs bitwise main's. The layer count
# is decided once at attach from free memory (PRAXIS_MOE_ENCODED_RESERVE_GB) and logged. Op microbenchmark
# (experiments/czeo/moe123/bench.py, job 1430; holder banks, skewed routing, us per layer main -> encoded):
#   T 1279 2273 -> 1950   2184 2439 -> 2078   2567 2547 -> 2213   3000 2626 -> 2336   3464 2731 -> 2482
#   T 4743 3103 -> 3152   6935 4137 -> 4267   (compute-bound: main's bf16 path)
PRAXIS_MOE_ENCODED_BANKS = True
PRAXIS_MOE_ENCODED_T = ((0, 4095),)

# PRAXIS_VAE_ENC_GRAPH (__init__.py, kernels/vae_fused.py build_encode_graphs; idea 162):
# praxis.vae_encode at the first call's [1,3,1,224,832] and the later / video call's [1,3,21,224,832] as CUDA
# graph replays, captured at warmup (after the eager first sights) into one shared private pool, each kept only
# if torch.equal with the eager body (fail closed). S0 (experiments/czeo/vae_enc_graph_bench.py, job 1723; holder
# VAE, eager vs replay alternating, CUDA-event wall per call, median): 1 frame 4.459 -> 4.187 ms, 21 frames
# 56.01 -> 55.28 ms (1.3%, at the op's noise, so not served); pools 390 + 830 MiB when captured smallest first.
# Idea 225 (main 42c5926: fold, rings, PIN_SMALLM, CUTLASS encoder convs; experiments/czeo/vae225_s0.py, job
# 2503): the 21-frame graph captures with the CUTLASS convs inside and is kept (A, B, A torch.equal); its pool
# 514 MiB beside the 1-frame one; op 49.63 -> 49.22 ms (paired -0.43 ms); in-process session ABBA (8 rounds,
# 16 pairs): later -1.15 ms (90% CI -1.43 .. -0.33), video -0.90 (CI -1.11 .. +0.44), first 0; all session
# hashes equal; reserved flat, no new segment or capture in a served call. Served: (1, 21), both graphs.
PRAXIS_VAE_ENC_GRAPH = (1, 21)

# PRAXIS_VAE_RING / PRAXIS_VAE_RING_MAX_MIB (__init__.py, kernels/vae_fused.py _held_input; idea
# 128): the fused VAE's chained causal-conv buffers as rings, at most 280 MiB each, so the previous pass's 2
# cache frames are not moved to the buffer's front every pass. S0 (experiments/czeo/vae_ring_s0.py, job 1834):
# those moves were 6.2 ms per video decode and 0.87 ms per later encode (plus the unavoidable cross-shape
# copies); the conv on a ring window is torch.equal to the conv on today's buffer at every level, offsets
# 0 / T / 2T. Passes per ring by data frames per pass: T 2 (decoder 1024 ch 28x104) 6, one move per decode
# instead of 10; T 4: 4, a later encode's chunks after the first (encoder L0 160 ch 112x416 and L1 320 ch
# 56x208: no move), decoder 512 ch 56x208 4 passes, 256 ch 112x416 and 1024 ch 56x208 2 (the cap); 512 ch
# 112x416 stays plain. k 12 for every T (job 1896: later -0.90, video -4.07 ms in process) held ~1.3 GiB more in
# ring frames no call reaches (34-50-frame encoder rings for its 18); {2: 12, 0: 4} left the server 3.93 GiB
# free at its peak (job 1941, rings in the main pool). Rings come from their own memory pool, allocated in the
# model's warmup. Outputs bitwise main's.
PRAXIS_VAE_RING = {2: 6, 0: 4}
PRAXIS_VAE_RING_MAX_MIB = 280.0

# PRAXIS_VAE_ENC_FOLD (__init__.py, kernels/vae_fused.py ENC_FOLD_FROM; idea 177): in the later /
# video call's 21-frame encode the first frame runs alone only through down block 2 and joins the 5 chunks'
# batched 14x52 tail (down block 3, mid, head) as a 1-frame chunk 0 (n = 6): the same windows, each conv /
# per-frame op at main's per-chunk bits (torch.equal latents). S0 (experiments/czeo/vae177_fold.py, job 2024;
# holder VAE after model.warmup, main vs fold alternating, CUDA-event wall, median): 21 frames 56.32 -> 55.79 ms
# (kineto GPU sum 55.18 -> 54.62; the first frame's segs 3..5 1.39 ms alone vs +0.65 ms in the batched tail),
# 1 frame unchanged (its graph kept).
PRAXIS_VAE_ENC_FOLD = True

# PRAXIS_VAE_PIN_SMALLM (__init__.py, kernels/vae_fused.py _PIN_SMALLM; idea 143): the small-M batched
# convs (decoder pass A's conv_in + ten 1024 -> 1024 convs over 12 latents at 14x52; the later encode's folded 14x52
# tail, eight 640 -> 640 convs + the 640 -> 96 head at n = 6) on a cudnn config with main's K walk and a larger CTA
# tile, each kept only where its first sight is torch.equal with the per-chunk convs. S0
# (experiments/czeo/smallm143/s0.py, jobs 2294 / 2300 / 2301; raw conv ms main -> pinned): 1024 -> 1024 1.604 ->
# 1.274 (x10), 48 -> 1024 0.401 -> 0.085, 640 -> 640 0.501 -> 0.442 (x8), 640 -> 96 0.140 -> 0.088. Outputs bitwise.
PRAXIS_VAE_PIN_SMALLM = True

# PRAXIS_VAE_PIN_TAP1 (__init__.py, kernels/vae_fused.py _PIN_TAP1; idea 178): the zero-cache 1-frame
# convs at 28x104 (down block 2: 320 -> 640, three 640 -> 640) on the 1-tap problem with main's split-K knobs, each
# kept only where its first sight is torch.equal with main's 3-tap conv. S0 (experiments/czeo/tap1pin178/s0b.py,
# job 2454; raw conv ms main -> pinned): 320 -> 640 0.571 -> 0.056, 640 -> 640 0.211 -> 0.084 (x3). Outputs bitwise.
PRAXIS_VAE_PIN_TAP1 = True

# PRAXIS_VAE_NORM_V2 (__init__.py, kernels/vae_single_pass.py _norm_silu_pad_v2_kernel; idea 198):
# the single-pass conv input re-tiled (input-aligned 16-byte w-vectors, one [4 R, BLOCK_W] load per accumulator
# trip, no channel splits, specialized strides) at the large w-contiguous norm inputs in _V2_TABLE; the same
# per-pixel math in the same order, still behind each shape's first-sight torch.equal guard. Sweep
# (experiments/czeo/vae_norm156.py, jobs 2445 / 2449): up3 181.9 -> 149.7 us, up2 91.7 -> 65.5 us per launch.
PRAXIS_VAE_NORM_V2 = True

# ---- idea 243 (branch 186) ----
# PRAXIS_VAE_DS_GATHER (__init__.py, kernels/vae_dsgather.py, vae_fused._ds_gather): down block 0's
# ZeroPad2d + stride-2 Conv2d on a Triton channels-last padded gather (no NCHW pad copy, no cudnn nchwToNhwc), kept
# per input key only where its first sight is torch.equal with main's module. S0 (experiments/czeo/dsgather243/s0.py,
# job 2741; same cudnn kernel sm80_xmma_fprop nhwc 256x64x32; torch.equal on 3 seeds): db0 N=4 0.302 -> 0.266 ms,
# N=20 1.804 -> 1.564 ms, N=1 0.103 -> 0.098 ms.
PRAXIS_VAE_DS_GATHER = True
