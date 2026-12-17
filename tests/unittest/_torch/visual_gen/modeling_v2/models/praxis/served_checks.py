# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU checks of the Praxis-1 target's served ops against their references (one GPU).

Ported from the cz-inference-engine optimization run's check (czeo-praxis, 2026-12-15); test_served_ops.py
runs each case as a test, and ``python served_checks.py [--models DIR] [--ckpt DIR]`` runs them all.

  a. ops: praxis.window_attention "flex" vs the dense reference on first-call and later-call windows
     at the real head shapes (24 query, 8 KV heads of 128); moe_experts; modulate_rows and
     decoder_block_modulation "triton" bitwise vs their references at the served widths;
     praxis.qk_rope_norm and praxis.attn_gate_merge "triton" bitwise equal to their references at
     encoder / decoder shapes; the fused norm chains (block_rms_norm, tap_norm, adaln_norm,
     expert_rms_norm "triton") bitwise vs their references at served shapes; praxis.expert_qk_rope_norm
     "triton" bitwise equal to its reference at the served action-expert shapes; the residual-stream
     ops (add_block_rms_norm, decoder_block_entry "triton") bitwise vs their references and main's
     eager composition at the served row counts
  b. tiny random DiT (CPU-sized, MoE blocks included): the serving ops vs the all-reference ops
  c. components (when the model store has them): the Qwen3.5-2B text tower and the Wan2.2 VAE built
     over resident weights (from_weights) equal the from_pretrained loads; encode shapes
  d. checkpoint (when --ckpt has config.json and weights): load + attach, warmup, a first and a later
     call of one episode; the serving ops vs the all-reference ops on the same calls (actions)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import ops

FAILS: list[str] = []
INFO: list[str] = []
_HELD_TAP1_PLANS: list = []   # case c, idea 178: replaced 1-tap plan dicts kept alive (graphs may launch their pins)


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def select_all(impl: str | None) -> None:
    """impl None: every praxis op on its reference; else the recipe's serving ops."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
    names = [n for n in ops.registered() if n.startswith("praxis.")]
    ops.select({n: "reference" for n in names})
    if impl is not None:
        ops.select(serving.sm120_ops())


def _check_window_sk(g, device, enc) -> None:
    """PRAXIS_WINDOW_SK (idea 99): the served "fa2" impls on the stream-K kernel (kernels/window_sk.py) for the
    encoder windows: vs the reference at the served windows, a new N (G 208), an odd G (101) and test
    layouts; repeats, row-slice views and token-major k bitwise; rows == the whole window's rows (bitwise);
    the streams pairs == per pass (bitwise)."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.attn_gate import attn_gate_merge_triton
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import (dense_mask, sk_gate_serves, sk_rows_gate_serves,
                                                     window_attention_fa2, window_attention_gated_ref,
                                                     window_attention_gated_sk,
                                                     window_attention_many_gated_streams,
                                                     window_attention_many_streams, window_attention_ref,
                                                     window_attention_rows_fa2, window_attention_rows_gated_sk,
                                                     window_attention_rows_many_gated_streams,
                                                     window_attention_rows_many_streams, window_attention_rows_ref)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import WindowLayout
    saved = settings.snapshot()
    prev = {n: ops.selected(n) for n in ("praxis.window_attention", "praxis.window_attention_rows",
                                         "praxis.attn_gate_merge", "praxis.window_attention_gated",
                                         "praxis.window_attention_rows_gated")}
    ops.select({"praxis.window_attention": "fa2", "praxis.window_attention_rows": "fa2",
                "praxis.attn_gate_merge": "triton", "praxis.window_attention_gated": "sk",
                "praxis.window_attention_rows_gated": "sk"})
    settings.apply({"PRAXIS_WINDOW_SK": ("first", "later")})
    try:
        layouts = (("encoder first G196", enc(196, 6, 0)), ("encoder first G187", enc(187, 6, 0)),
                   ("encoder first G208 (new N)", enc(208, 6, 0)), ("encoder first G101 (odd)", enc(101, 6, 0)),
                   ("encoder later G196", enc(196, 12, 6)), ("encoder later G187", enc(187, 12, 6)),
                   ("encoder later G101 (odd)", enc(101, 12, 6)),
                   ("test later", WindowLayout(num_global=100, frames=12, tokens_per_frame=64, chunk_frames=6,
                                               num_clean_frames=6)),
                   ("three chunks two clean", WindowLayout(num_global=40, frames=18, tokens_per_frame=32,
                                                           chunk_frames=6, num_clean_frames=12)))
        pairs = {}
        for name, layout in layouts:
            n, gl = layout.num_tokens, layout.num_global
            r = layout.frames * layout.tokens_per_frame
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, n, 1024, generator=g).to(device, torch.bfloat16).view(1, n, 8, 128).permute(0, 2, 1, 3)
            out, again = window_attention_fa2(q, k, v, layout), window_attention_fa2(q, k, v, layout)
            ref = window_attention_ref(q, k, v, layout)
            settings.apply({"PRAXIS_WINDOW_SK": ()})
            main_out = window_attention_fa2(q, k, v, layout)
            settings.apply({"PRAXIS_WINDOW_SK": ("first", "later")})
            d, dm = ops.compare(out, ref), ops.compare(main_out, ref)
            # Judged against the fp64 oracle (coach note 1495): the bf16 SDPA reference is itself rounded, and
            # its kernel choice moves with the PyTorch release, so it is no yardstick for two other kernels.
            oracle = window_attention_ref(q.double(), k.double(), v.double(), layout)
            do, dmo = ops.compare(out, oracle), ops.compare(main_out, oracle)
            check(not torch.equal(out, main_out) and d.cosine > 0.9999 and d.rel_l2 < 1e-2
                  and do.rel_l2 <= 1.25 * dmo.rel_l2 and torch.equal(out, again),
                  f"a. window attention stream-K vs reference, {name} N={n} ({d}; fa2 {dm}; vs fp64: stream-K "
                  f"{do.rel_l2:.3e}, fa2 {dmo.rel_l2:.3e}); repeat bitwise equal")
            if name.startswith("encoder later G1"):
                # coach note 1495(A): error vs an fp64 oracle on the same bf16 inputs, stream-K no larger than
                # the reference op's (or FA2's)
                mask = dense_mask(layout, device)
                hq_, hk_ = q.shape[1], k.shape[1]
                sc = (q.double() @ k.double().repeat_interleave(hq_ // hk_, 1).transpose(-1, -2)) * 128 ** -0.5
                sc.masked_fill_(~mask, float("-inf"))
                orc = torch.softmax(sc, -1) @ v.double().repeat_interleave(hq_ // hk_, 1)
                del sc
                e_sk, e_ref, e_fa2 = (float((t.double() - orc).norm() / orc.norm()) for t in (out, ref, main_out))
                del orc
                check(e_sk <= max(e_ref, e_fa2),
                      f"a. window attention stream-K vs fp64 oracle, {name}: rel_l2 {e_sk:.4e} <= reference "
                      f"{e_ref:.4e} / fa2 {e_fa2:.4e}")
            qb = torch.zeros(1, 24, n + 12, 128, dtype=q.dtype, device=device)
            kb = torch.zeros(1, 8, n + 12, 128, dtype=q.dtype, device=device)
            qb[:, :, 7:7 + n], kb[:, :, 7:7 + n] = q, k
            kt = k.transpose(1, 2).contiguous().transpose(1, 2)
            vh = v.contiguous()
            check(torch.equal(window_attention_fa2(qb[:, :, 7:7 + n], kb[:, :, 7:7 + n], v, layout), out)
                  and torch.equal(window_attention_fa2(q, kt, v, layout), out)
                  and torch.equal(window_attention_fa2(q, k, vh, layout), out),
                  f"a. window attention stream-K on row-slice views / token-major k / head-major v == (bitwise), {name}")
            qr = q[:, :, gl:gl + r].contiguous()
            rows = window_attention_rows_fa2(qr, k, vh, layout, gl)
            ref_rows = window_attention_rows_ref(qr, k, v, layout, gl)
            dr = ops.compare(rows, ref_rows)
            check(torch.equal(rows, out.narrow(2, gl, r)) and torch.equal(rows, window_attention_rows_fa2(qr, k, vh, layout, gl))
                  and dr.cosine > 0.9999 and dr.rel_l2 < 1e-2,
                  f"a. window_attention_rows stream-K == rows [{gl}, {gl + r}) of the whole-window stream-K call "
                  f"(bitwise, repeat), {name} (vs reference {dr})")
            # idea 182 (PRAXIS_SK_GATE_EPILOGUE): the gated stream-K store == attn_gate_merge "triton" of the
            # ungated output (bitwise), whole window (both launches) and rows; off -> main's two ops
            gate = (torch.randn(1, n + 5, 24, generator=g) * 3).to(device, torch.bfloat16).narrow(1, 2, n)
            gate_r = gate.narrow(1, gl, r)
            settings.apply({"PRAXIS_SK_GATE_EPILOGUE": True})
            fused = window_attention_gated_sk(q, k, v, layout, gate)
            fused_r = window_attention_rows_gated_sk(qr, k, vh, layout, gl, gate_r)
            served = sk_gate_serves(q, k, v, layout, gate) and sk_rows_gate_serves(qr, k, vh, layout, gl, gate_r)
            settings.apply({"PRAXIS_SK_GATE_EPILOGUE": False})
            off = window_attention_gated_sk(q, k, v, layout, gate)
            settings.apply({"PRAXIS_SK_GATE_EPILOGUE": True})
            comp = attn_gate_merge_triton(out, gate)
            dg = ops.compare(fused, window_attention_gated_ref(q, k, v, layout, gate))
            check(served and torch.equal(fused, comp) and torch.equal(off, comp)
                  and torch.equal(fused_r, attn_gate_merge_triton(rows, gate_r))
                  and torch.equal(fused_r, fused.narrow(1, gl, r))
                  and torch.equal(fused, window_attention_gated_sk(q, k, v, layout, gate))
                  and dg.cosine > 0.9999 and dg.rel_l2 < 1e-2,
                  f"a. stream-K gated store (idea 182) == SK + attn_gate_merge triton (bitwise; whole window, rows, "
                  f"setting off, repeat), {name} (vs reference {dg})")
            if name.startswith("encoder") and gl in (196, 187):
                pairs.setdefault(name.split()[1], []).append((q, k, v, layout, out, qr, vh, rows, gate, gate_r,
                                                              fused, fused_r))
        for call, items in pairs.items():
            qs, ks, vs, lays = [t[0] for t in items], [t[1] for t in items], [t[2] for t in items], [t[3] for t in items]
            got = [window_attention_many_streams(qs, ks, vs, lays) for _ in range(3)]
            got_rows = [window_attention_rows_many_streams([t[5] for t in items], ks, [t[6] for t in items], lays,
                                                           [lay.num_global for lay in lays]) for _ in range(3)]
            torch.cuda.synchronize(device)
            check(all(torch.equal(a, t[4]) for outs in got for a, t in zip(outs, items))
                  and all(torch.equal(a, t[7]) for outs in got_rows for a, t in zip(outs, items)),
                  f"a. stream-K window_attention_many / rows_many streams == per pass (bitwise, 3 repeats), {call}")
            got_g = [window_attention_many_gated_streams(qs, ks, vs, lays, [t[8] for t in items]) for _ in range(3)]
            got_gr = [window_attention_rows_many_gated_streams([t[5] for t in items], ks, [t[6] for t in items], lays,
                                                               [lay.num_global for lay in lays], [t[9] for t in items])
                      for _ in range(3)]
            torch.cuda.synchronize(device)
            check(all(torch.equal(a, t[10]) for outs in got_g for a, t in zip(outs, items))
                  and all(torch.equal(a, t[11]) for outs in got_gr for a, t in zip(outs, items)),
                  f"a. stream-K gated many / rows_many streams == per pass (bitwise, 3 repeats), {call}")
        # idea 196: on stream-K the live window (idea 148, first_chunk) and rows_sk at its span == the whole
        # window's live rows (bitwise): each noised chunk is its own launch, so the whole window's last chunk
        # is scheduled as the live window's span alone; whole-window rows at its span == its span rows
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import window_segments
        for name, (gl, fr, cl, ch, tpf_) in (("later G196", (196, 12, 6, 6, 182)), ("later G187", (187, 12, 6, 6, 182)),
                                             ("later G208 (new N)", (208, 12, 6, 6, 182)),
                                             ("three chunks two clean", (40, 18, 12, 6, 32))):
            whole = WindowLayout(num_global=gl, frames=fr, tokens_per_frame=tpf_, chunk_frames=ch, num_clean_frames=cl)
            dead_f = fr - ch
            live_l = WindowLayout(num_global=gl, frames=ch, tokens_per_frame=tpf_, chunk_frames=ch,
                                  num_clean_frames=cl, first_chunk=dead_f // ch)
            n, dr, nr = whole.num_tokens, dead_f * tpf_, fr * tpf_
            idx = torch.cat([torch.arange(gl), torch.arange(gl + dr, n)]).to(device)
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            full = window_attention_fa2(q, k, v, whole)
            span = window_attention_rows_fa2(q[:, :, gl:gl + nr].contiguous(), k, v, whole, gl)
            ql, kl, vl = (t.index_select(2, idx).contiguous() for t in (q, k, v))
            got = [window_attention_fa2(ql, kl, vl, live_l) for _ in range(2)]
            rows = window_attention_rows_fa2(ql[:, :, gl:gl + ch * tpf_].contiguous(), kl, vl, live_l, gl)
            check(len(window_segments(whole)) > len(window_segments(live_l))
                  and all(torch.equal(o, full.index_select(2, idx)) for o in got)
                  and torch.equal(rows, full.narrow(2, gl + dr, ch * tpf_)) and torch.equal(span, full.narrow(2, gl, nr)),
                  f"a. stream-K live window (idea 196) {name}: live window and rows at its span == the whole "
                  f"window's live rows; whole rows at the span == its span rows (bitwise, repeat)")
    finally:
        settings.apply(saved)
        ops.select(prev)


def case_ops(device) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import window_attention_flex, window_attention_ref
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import WindowLayout
    g = torch.Generator(device="cpu").manual_seed(0)
    # first call: one chunk of 6 latent frames; later call: 2 chunks with one clean chunk
    for name, layout in (("first", WindowLayout(num_global=4 + 64 + 32, frames=6, tokens_per_frame=64, chunk_frames=6)),
                         ("later", WindowLayout(num_global=4 + 64 + 32, frames=12, tokens_per_frame=64, chunk_frames=6,
                                                num_clean_frames=6))):
        n = layout.num_tokens
        q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
        k, v = (torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16) for _ in range(2))
        d = ops.compare(window_attention_flex(q, k, v, layout), window_attention_ref(q, k, v, layout))
        check(d.cosine > 0.9999 and d.rel_l2 < 1e-2, f"a. window attention flex vs reference, {name} window N={n} ({d})")

    # served "cudnn": decoder windows (4 registers, no clean frames) as the dense per-chunk
    # decomposition on cuDNN SDPA, at the served Ns with main's layouts (q, k contiguous head-major
    # from qk_rope_norm; v a head view of the token-major projection); any other window is flex.
    if device.type == "cuda":
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import dense_supported, window_attention_cudnn
        for name, layout in (("decoder first", WindowLayout(num_global=4, frames=6, tokens_per_frame=728, chunk_frames=6)),
                             ("decoder later", WindowLayout(num_global=4, frames=12, tokens_per_frame=728, chunk_frames=6))):
            n = layout.num_tokens
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, n, 1024, generator=g).to(device, torch.bfloat16).view(1, n, 8, 128).permute(0, 2, 1, 3)
            out, again = window_attention_cudnn(q, k, v, layout), window_attention_cudnn(q, k, v, layout)
            ref = window_attention_ref(q, k, v, layout)
            d, dm = ops.compare(out, ref), ops.compare(window_attention_flex(q, k, v, layout), ref)
            check(dense_supported(q, k, v, layout) and d.cosine > 0.9999 and d.rel_l2 < 1e-2 and torch.equal(out, again),
                  f"a. window attention cudnn vs reference, {name} N={n} ({d}; flex {dm}); repeat bitwise equal")
            # the batched decoder pair (PRAXIS_DECODER_ROW_BATCH): q / k [2, H, N, D] from one qk_rope_norm,
            # v a head view of one [2, N, 1024] projection; each pass attends on its [b:b+1] views, which
            # keep the cuDNN path (no flex fallback) and equal the pass's own contiguous call
            q2 = torch.randn(2, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k2 = torch.randn(2, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v2 = torch.randn(2, n, 1024, generator=g).to(device, torch.bfloat16).view(2, n, 8, 128).permute(0, 2, 1, 3)
            views = [window_attention_cudnn(q2[i:i + 1], k2[i:i + 1], v2[i:i + 1], layout) for i in range(2)]
            own = [window_attention_cudnn(q2[i:i + 1].contiguous(), k2[i:i + 1].contiguous(),
                                          v2[i].transpose(0, 1).contiguous().view(1, n, 8, 128).permute(0, 2, 1, 3),
                                          layout) for i in range(2)]
            refs = [window_attention_ref(q2[i:i + 1], k2[i:i + 1], v2[i:i + 1], layout) for i in range(2)]
            dv = ops.compare(views[1], refs[1])
            check(all(dense_supported(q2[i:i + 1], k2[i:i + 1], v2[i:i + 1], layout) for i in range(2))
                  and all(torch.equal(a, b) for a, b in zip(views, own)) and dv.cosine > 0.9999,
                  f"a. window attention cudnn at B=2 per-pass views == each pass's own call (bitwise), {name} "
                  f"N={n} (vs reference {dv})")
            # idea 105: one chunk (the decoder at N 4372) attends the whole [2, ...] batch in one call
            # (GatedAttention.forward_batched); each row bitwise its per-pass call, and vs the reference.
            # K chunks keep B = 1 (dense_supported refuses B = 2 there; forward_batched stays per pass).
            if layout.num_chunks == 1:
                from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import _batched_window_supported
                prev_wa = ops.selected("praxis.window_attention")
                ops.select({"praxis.window_attention": "fa2"})
                snap2 = [t.clone() for t in (q2, k2, v2)]
                b2 = [window_attention_cudnn(q2, k2, v2, layout) for _ in range(3)]
                d2 = [ops.compare(b2[0][i:i + 1], refs[i]) for i in range(2)]
                check(dense_supported(q2, k2, v2, layout) and _batched_window_supported(q2, k2, v2, layout)
                      and all(torch.equal(o[i:i + 1], views[i]) for o in b2 for i in range(2))
                      and all(d.cosine > 0.9999 and d.rel_l2 < 1e-2 for d in d2)
                      and all(torch.equal(a, b) for a, b in zip(snap2, (q2, k2, v2))),
                      f"a. window attention cudnn at B=2 (one call) rows == per-pass calls (bitwise, 3 repeats, "
                      f"inputs unchanged), {name} N={n} (vs reference {'; '.join(str(d) for d in d2)})")
                ops.select({"praxis.window_attention": prev_wa})
            else:
                from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import _batched_window_supported
                check(not dense_supported(q2, k2, v2, layout) and not _batched_window_supported(q2, k2, v2, layout),
                      f"a. window attention cudnn at B=2 refused for K={layout.num_chunks} chunks, {name} N={n}")
        for name, layout in (("encoder first", WindowLayout(num_global=196, frames=6, tokens_per_frame=182, chunk_frames=6)),
                             ("encoder later", WindowLayout(num_global=196, frames=12, tokens_per_frame=182, chunk_frames=6,
                                                            num_clean_frames=6))):
            n = layout.num_tokens
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k, v = (torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16) for _ in range(2))
            check(not dense_supported(q, k, v, layout)
                  and torch.equal(window_attention_cudnn(q, k, v, layout), window_attention_flex(q, k, v, layout)),
                  f"a. window attention cudnn on {name} N={n} is flex (bitwise)")

        # served "fa2": encoder windows (first call [G | N0], later call [G | N0 | N1 | C0]) as one
        # FlashInfer FA2 launch over the layout's segments; decoder windows stay on cudnn (bitwise).
        # Served Ns (guided G 196 / unguided G 187), a new N (G 208) and a test-size window; main's
        # layouts (v a head view of the token-major projection) and row slices of a pair buffer.
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import (dense_mask, fa2_supported, window_attention_fa2,
                                                         window_segments)
        enc = lambda g_, fr, cl: WindowLayout(num_global=g_, frames=fr, tokens_per_frame=182,  # noqa: E731
                                              chunk_frames=6, num_clean_frames=cl)
        for name, layout in (("encoder first G196", enc(196, 6, 0)), ("encoder first G187", enc(187, 6, 0)),
                             ("encoder first G208 (new N)", enc(208, 6, 0)),
                             ("encoder later G196", enc(196, 12, 6)), ("encoder later G187", enc(187, 12, 6)),
                             ("encoder later G208 (new N)", enc(208, 12, 6)),
                             ("test later", WindowLayout(num_global=100, frames=12, tokens_per_frame=64, chunk_frames=6,
                                                          num_clean_frames=6)),
                             ("three chunks two clean", WindowLayout(num_global=40, frames=18, tokens_per_frame=32,
                                                                     chunk_frames=6, num_clean_frames=12))):
            n = layout.num_tokens
            seg_mask = torch.zeros(n, n, dtype=torch.bool, device=device)
            for qs, qe, rngs in window_segments(layout):
                for a, b in rngs:
                    seg_mask[qs:qe, a:b] = True
            check(torch.equal(seg_mask, dense_mask(layout, device)), f"a. fa2 segments == window mask, {name} N={n}")
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, n, 1024, generator=g).to(device, torch.bfloat16).view(1, n, 8, 128).permute(0, 2, 1, 3)
            out, again = window_attention_fa2(q, k, v, layout), window_attention_fa2(q, k, v, layout)
            ref = window_attention_ref(q, k, v, layout)
            d, dm = ops.compare(out, ref), ops.compare(window_attention_flex(q, k, v, layout), ref)
            check(fa2_supported(q, k, v, layout) and not dense_supported(q, k, v, layout)
                  and d.cosine > 0.9999 and d.rel_l2 < 1e-2 and torch.equal(out, again),
                  f"a. window attention fa2 vs reference, {name} N={n} ({d}; flex {dm}); repeat bitwise equal")
            # the same window as rows [7, 7 + n) of a larger [1, ., 7 + n + 5, .] buffer (non-zero offsets)
            qb = torch.zeros(1, 24, n + 12, 128, dtype=q.dtype, device=device)
            kb = torch.zeros(1, 8, n + 12, 128, dtype=q.dtype, device=device)
            vb = torch.zeros(1, n + 12, 1024, dtype=q.dtype, device=device)
            qb[:, :, 7:7 + n], kb[:, :, 7:7 + n] = q, k
            vb[:, 7:7 + n] = v.permute(0, 2, 1, 3).reshape(1, n, 1024)
            vs = vb[:, 7:7 + n].view(1, n, 8, 128).permute(0, 2, 1, 3)
            check(torch.equal(window_attention_fa2(qb[:, :, 7:7 + n], kb[:, :, 7:7 + n], vs, layout), out),
                  f"a. window attention fa2 on row-slice views == contiguous inputs (bitwise), {name}")
            # idea 100: k stored token-major (qk_rope_norm k_token_major) shares v's strides, so FA2 reads
            # both as one NHD page-size-1 cache with no copy; bitwise main's head-major k + copied v
            from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import _token_major_kv, fa2_wants_token_major_kv
            kt = k.transpose(1, 2).contiguous().transpose(1, 2)
            outs_t = [window_attention_fa2(q, kt, v, layout) for _ in range(3)]
            prev_sel = ops.selected("praxis.window_attention")
            ops.select({"praxis.window_attention": "fa2"})
            wants = fa2_wants_token_major_kv(layout, 1, 24, 8, 128, torch.bfloat16, device)
            ops.select({"praxis.window_attention": "reference"})
            wants_ref = fa2_wants_token_major_kv(layout, 1, 24, 8, 128, torch.bfloat16, device)
            ops.select({"praxis.window_attention": prev_sel})
            check(_token_major_kv(kt, v) and not _token_major_kv(k, v) and wants and not wants_ref
                  and all(torch.equal(o, out) for o in outs_t),
                  f"a. window attention fa2 with token-major k (NHD, no copy) == head-major k (bitwise, 3 repeats), {name}")
        for name, layout in (("decoder first", WindowLayout(num_global=4, frames=6, tokens_per_frame=728, chunk_frames=6)),
                             ("decoder later", WindowLayout(num_global=4, frames=12, tokens_per_frame=728, chunk_frames=6))):
            n = layout.num_tokens
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, n, 1024, generator=g).to(device, torch.bfloat16).view(1, n, 8, 128).permute(0, 2, 1, 3)
            check(torch.equal(window_attention_fa2(q, k, v, layout), window_attention_cudnn(q, k, v, layout)),
                  f"a. window attention fa2 on {name} N={n} is cudnn (bitwise)")
            prev_sel = ops.selected("praxis.window_attention")
            ops.select({"praxis.window_attention": "fa2"})
            check(not any(fa2_wants_token_major_kv(layout, b_, 24, 8, 128, torch.bfloat16, device) for b_ in (1, 2)),
                  f"a. decoder {name} keeps head-major k (no token-major request at B=1 or B=2)")
            ops.select({"praxis.window_attention": prev_sel})

        # served "streams" (praxis.window_attention_many): the guided + unguided pair, pass 1 on a
        # side stream; each output bitwise the per-pass praxis.window_attention (served fa2), and
        # against the reference op. Served pairs: decoder 4372 / 8740, encoder G196 + G187.
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import window_attention_many_ref, window_attention_many_streams
        prev = ops.selected("praxis.window_attention")
        ops.select({"praxis.window_attention": "fa2"})
        dec_l = lambda fr: WindowLayout(num_global=4, frames=fr, tokens_per_frame=728, chunk_frames=6)  # noqa: E731
        for name, lays in (("decoder first", (dec_l(6), dec_l(6))), ("encoder first", (enc(196, 6, 0), enc(187, 6, 0))),
                           ("decoder later", (dec_l(12), dec_l(12))), ("encoder later", (enc(196, 12, 6), enc(187, 12, 6))),
                           ("single (sequential fallback)", (enc(196, 6, 0),))):
            qs, ks, vs = [], [], []
            for lay in lays:
                n = lay.num_tokens
                qs.append(torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16))
                ks.append(torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16))
                vs.append(torch.randn(1, n, 1024, generator=g).to(device, torch.bfloat16)
                          .view(1, n, 8, 128).permute(0, 2, 1, 3))
            snap = [t.clone() for t in qs + ks + vs]
            per = [window_attention_fa2(q, k, v, lay) for q, k, v, lay in zip(qs, ks, vs, lays)]
            got = [window_attention_many_streams(qs, ks, vs, list(lays)) for _ in range(3)]
            torch.cuda.synchronize(device)
            refs = window_attention_many_ref(qs, ks, vs, list(lays))
            ds = [ops.compare(o, r) for o, r in zip(got[0], refs)]
            check(all(torch.equal(a, b) for outs in got for a, b in zip(outs, per))
                  and all(d.cosine > 0.9999 and d.rel_l2 < 1e-2 for d in ds)
                  and all(torch.equal(a, b) for a, b in zip(snap, qs + ks + vs)),
                  f"a. window_attention_many streams == per-pass fa2 (bitwise, 3 repeats, inputs unchanged), "
                  f"{name} N={[lay.num_tokens for lay in lays]} (vs reference {'; '.join(str(d) for d in ds)})")

        # served praxis.window_attention_rows "fa2" (idea 36's step-2 encoder rows): the noised rows'
        # queries against the whole window's k / v, bitwise the same rows of the whole-window fa2 call;
        # its reference (the dense mask's rows) vs the whole-window reference; rows_many "streams" ==
        # per pass; a range that is not whole segments takes the reference.
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import (window_attention_rows_fa2, window_attention_rows_many_streams,
                                                         window_attention_rows_ref)
        prev_rows = ops.selected("praxis.window_attention_rows")
        ops.select({"praxis.window_attention_rows": "fa2"})
        pair_q, pair_k, pair_v, pair_l, pair_full, tile_full = [], [], [], [], [], []
        for name, layout in (("encoder first G196", enc(196, 6, 0)), ("encoder first G187", enc(187, 6, 0)),
                             ("encoder later G196", enc(196, 12, 6)), ("encoder later G187", enc(187, 12, 6)),
                             ("three chunks two clean", WindowLayout(num_global=40, frames=18, tokens_per_frame=32,
                                                                     chunk_frames=6, num_clean_frames=12))):
            n, gl = layout.num_tokens, layout.num_global
            r = layout.frames * layout.tokens_per_frame
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            full = window_attention_fa2(q, k, v, layout)
            qr = q[:, :, gl:gl + r].contiguous()
            rows, again = window_attention_rows_fa2(qr, k, v, layout, gl), window_attention_rows_fa2(qr, k, v, layout, gl)
            ref_rows = window_attention_rows_ref(qr, k, v, layout, gl)
            ref = window_attention_ref(q, k, v, layout).narrow(2, gl, r)
            d, dm = ops.compare(rows, ref), ops.compare(full.narrow(2, gl, r), ref)
            check(torch.equal(rows, full.narrow(2, gl, r)) and torch.equal(rows, again)
                  and ops.compare(ref_rows, ref).cosine > 0.99999 and d.cosine > 0.9999 and d.rel_l2 < 1e-2,
                  f"a. window_attention_rows fa2 == rows [{gl}, {gl + r}) of window_attention fa2 (bitwise, repeat), "
                  f"{name} N={n} (vs reference {d}; whole-window fa2 {dm})")
            if gl > 100:
                pair_q.append(qr)
                pair_k.append(k)
                pair_v.append(v)
                pair_l.append(layout)
                pair_full.append(rows)
                tile_full.append((q, k, v, layout))
        odd = window_attention_rows_fa2(q[:, :, 1:5].contiguous(), k, v, layout, 1)
        check(torch.equal(odd, window_attention_rows_ref(q[:, :, 1:5].contiguous(), k, v, layout, 1)),
              "a. window_attention_rows fa2 on rows that are not whole segments takes the reference")
        for i in (0, 2):
            got = [window_attention_rows_many_streams(pair_q[i:i + 2], pair_k[i:i + 2], pair_v[i:i + 2],
                                                      pair_l[i:i + 2], [lay.num_global for lay in pair_l[i:i + 2]])
                   for _ in range(3)]
            torch.cuda.synchronize(device)
            check(all(torch.equal(a, b) for outs in got for a, b in zip(outs, pair_full[i:i + 2])),
                  f"a. window_attention_rows_many streams == per-pass rows fa2 (bitwise, 3 repeats), "
                  f"N={[lay.num_tokens for lay in pair_l[i:i + 2]]}")

        # idea 148, the encoder's live window [G | noised chunks first_chunk.. | clean] (WindowLayout
        # first_chunk): its segments == its window mask == the whole window's mask on the live rows; fa2 over
        # it (head-major and token-major k) == the whole window's fa2 on every live row (bitwise: each segment
        # the same keys in the same order); window_attention_rows on its last chunk == those rows; its
        # reference rows vs the whole window's reference
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import WindowLayout as _WL
        for name, (gl, fr, cl, ch, tpf_) in (("later G196", (196, 12, 6, 6, 182)), ("later G187", (187, 12, 6, 6, 182)),
                                             ("later G208 (new N)", (208, 12, 6, 6, 182)),
                                             ("three chunks two clean", (40, 18, 12, 6, 32))):
            whole = _WL(num_global=gl, frames=fr, tokens_per_frame=tpf_, chunk_frames=ch, num_clean_frames=cl)
            dead_f = fr - ch
            live_l = _WL(num_global=gl, frames=ch, tokens_per_frame=tpf_, chunk_frames=ch, num_clean_frames=cl,
                         first_chunk=dead_f // ch)
            n, nl, dr = whole.num_tokens, live_l.num_tokens, dead_f * tpf_
            idx = torch.cat([torch.arange(gl), torch.arange(gl + dr, n)]).to(device)
            seg_mask = torch.zeros(nl, nl, dtype=torch.bool, device=device)
            for qs, qe, rngs in window_segments(live_l):
                for a, b in rngs:
                    seg_mask[qs:qe, a:b] = True
            wm = dense_mask(whole, device).index_select(0, idx).index_select(1, idx)
            q = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
            k = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            v = torch.randn(1, 8, n, 128, generator=g).to(device, torch.bfloat16)
            full = window_attention_fa2(q, k, v, whole)
            ql, kl, vl = (t.index_select(2, idx).contiguous() for t in (q, k, v))
            got = [window_attention_fa2(ql, kl, vl, live_l) for _ in range(2)]
            kt = kl.transpose(1, 2).contiguous().transpose(1, 2)
            vt = vl.transpose(1, 2).contiguous().transpose(1, 2)
            got_t = window_attention_fa2(ql, kt, vt, live_l)
            rows = window_attention_rows_fa2(ql[:, :, gl:gl + ch * tpf_].contiguous(), kl, vl, live_l, gl)
            ref_live = window_attention_ref(ql, kl, vl, live_l)
            d = ops.compare(ref_live, window_attention_ref(q, k, v, whole).index_select(2, idx))
            check(live_l.full_tokens == n and torch.equal(seg_mask, dense_mask(live_l, device))
                  and torch.equal(seg_mask, wm)
                  and all(torch.equal(o, full.index_select(2, idx)) for o in got) and torch.equal(got_t, got[0])
                  and torch.equal(rows, full.narrow(2, gl + dr, ch * tpf_)) and d.cosine > 0.99999,
                  f"a. live window (idea 148) {name} N={nl} of {n}: segments == mask == the whole window's on the "
                  f"live rows; fa2 (head-major, token-major) and rows fa2 == the whole window's fa2 rows (bitwise, "
                  f"repeat); reference vs whole reference {d}")
        # PRAXIS_FA2_TILE_ORDER (idea 147): interleaved work tiles on the rows and whole plans == FlashInfer's order
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czie_settings
        saved_order = czie_settings.snapshot()
        try:
            got = {}
            for order in ((), ("rows", "whole")):
                czie_settings.apply({"PRAXIS_FA2_TILE_ORDER": order})
                got[order] = ([window_attention_rows_fa2(q_, k_, v_, l_, l_.num_global)
                               for q_, k_, v_, l_ in zip(pair_q, pair_k, pair_v, pair_l)]
                              + [window_attention_fa2(q_, k_, v_, l_) for q_, k_, v_, l_ in tile_full])
        finally:
            czie_settings.apply(saved_order)
        a_, b_ = got[()], got[("rows", "whole")]
        check(len(a_) == len(pair_q) + len(tile_full) and all(torch.equal(x, y) for x, y in zip(a_, b_)),
              f"a. PRAXIS_FA2_TILE_ORDER rows+whole == FlashInfer's tile order (bitwise), N="
              f"{[lay.num_tokens for lay in pair_l]}")
        _check_window_sk(g, device, enc)
        ops.select({"praxis.window_attention_rows": prev_rows})
        ops.select({"praxis.window_attention": prev})

    # GatedAttention glue at the real head shapes (24 q / 8 kv heads of 128, 64 rotating channels):
    # fused rope + fp32 q/k RMSNorm and the fused sigmoid gate + token-major merge, bitwise vs reference
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import attn_gate_merge_ref
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.attn_gate import attn_gate_merge_triton
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.qk_rope_norm import qk_rope_norm_triton
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.rope import RotaryTable, qk_rope_norm_ref
    rt = RotaryTable(dim=128, effective_dim=64, base=10000, table_size=4096)
    # served token counts (DROID): encoder guided / unguided pass, decoder; first and later call
    for name, n in (("encoder first", 1280), ("encoder first unguided", 1279), ("decoder first", 4372),
                    ("encoder later", 3464), ("encoder later unguided", 3463), ("decoder later", 8740)):
        q = (torch.randn(1, n, 24 * 128, generator=g) * 3).to(device, torch.bfloat16)
        k = (torch.randn(1, n, 8 * 128, generator=g) * 3).to(device, torch.bfloat16)
        table = rt(torch.randint(0, 200000, (1, n), generator=g).to(device))
        qw, kw = ((torch.randn(128, generator=g) * 0.3).to(device, torch.bfloat16) for _ in range(2))
        fast = qk_rope_norm_triton(q, k, table, qw, kw, 1e-6, 24, 8, 128)
        ref = qk_rope_norm_ref(q, k, table, qw, kw, 1e-6, 24, 8, 128)
        again = qk_rope_norm_triton(q, k, table, qw, kw, 1e-6, 24, 8, 128)
        check(all(torch.equal(a, b) and torch.equal(a, c) and a.is_contiguous() for a, b, c in zip(fast, ref, again)),
              f"a. qk_rope_norm triton == reference (bitwise), {name} N={n}; repeat bitwise equal")
        # idea 100: k stored token-major ([1, N, Hkv, D] storage, head view) and q + k in one launch
        # (served) vs two per-tensor launches: the same values bitwise, and the reference's k_token_major
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import qk_rope_norm as qrn
        ref_t = qk_rope_norm_ref(q, k, table, qw, kw, 1e-6, 24, 8, 128, k_token_major=True)
        tm_stride = (n * 8 * 128, 128, 8 * 128, 1)
        res = {}
        for single in (True, False):
            qrn.SINGLE_LAUNCH[0] = single
            res[single] = (qk_rope_norm_triton(q, k, table, qw, kw, 1e-6, 24, 8, 128),
                           qk_rope_norm_triton(q, k, table, qw, kw, 1e-6, 24, 8, 128, k_token_major=True))
        qrn.SINGLE_LAUNCH[0] = True
        check(all(torch.equal(a, b) for a, b in zip(ref, ref_t)) and ref_t[1].stride() == tm_stride
              and all(torch.equal(a, b) for r in res.values() for pair in r for a, b in zip(pair, ref))
              and all(r[1][1].stride() == tm_stride and r[1][0].is_contiguous() and r[0][1].is_contiguous()
                      for r in res.values()),
              f"a. qk_rope_norm k_token_major (triton one launch / two launches, reference) == reference "
              f"(bitwise, token-major k strides), {name} N={n}")
        if name.startswith("decoder"):
            # the batched decoder pair: [2, N, .] in one launch (served) == two launches == reference
            q2 = torch.cat([q, (torch.randn(1, n, 24 * 128, generator=g) * 3).to(device, torch.bfloat16)])
            k2 = torch.cat([k, (torch.randn(1, n, 8 * 128, generator=g) * 3).to(device, torch.bfloat16)])
            r2 = qk_rope_norm_ref(q2, k2, table, qw, kw, 1e-6, 24, 8, 128)
            got2 = []
            for single in (True, False):
                qrn.SINGLE_LAUNCH[0] = single
                got2.append(qk_rope_norm_triton(q2, k2, table, qw, kw, 1e-6, 24, 8, 128))
            qrn.SINGLE_LAUNCH[0] = True
            check(all(torch.equal(a, b) and a.is_contiguous() for o in got2 for a, b in zip(o, r2)),
                  f"a. qk_rope_norm triton at B=2 (one launch / two launches) == reference (bitwise), {name} N={n}")
        attn = torch.randn(1, 24, n, 128, generator=g).to(device, torch.bfloat16)
        logits = (torch.randn(1, n, 24, generator=g) * 4).to(device, torch.bfloat16)
        out, ref_g = attn_gate_merge_triton(attn, logits), attn_gate_merge_ref(attn, logits)
        check(torch.equal(out, ref_g) and torch.equal(out, attn_gate_merge_triton(attn, logits)),
              f"a. attn_gate_merge triton == reference (bitwise), {name} N={n}; repeat bitwise equal")
        if name.startswith("decoder"):
            # into one pass's slot of the batched decoder pair's [2, N, H * D] buffer (out=)
            buf = torch.full((2, n, 24 * 128), float("nan"), device=device, dtype=torch.bfloat16)
            attn_gate_merge_triton(attn, logits, out=buf[1:2])
            buf_r = torch.full_like(buf, float("nan"))
            attn_gate_merge_ref(attn, logits, out=buf_r[1:2])
            check(torch.equal(buf[1:2], out) and torch.equal(buf_r[1:2], out) and bool(buf[0].isnan().all()),
                  f"a. attn_gate_merge triton / reference out= slot == returned (bitwise), {name} N={n}; "
                  "the other slot untouched")

    # fused norm chains (triton) vs their reference bodies at served shapes: bitwise equal, repeat equal
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import norms
    s = torch.tensor(1 / 5 ** 0.5, dtype=torch.bfloat16, device=device)
    bf = lambda *sh, std=1.0, mean=0.0: (torch.randn(*sh, generator=g) * std + mean).to(device, torch.bfloat16)  # noqa: E731
    norm_cases = [
        ("block_rms_norm", norms.block_rms_norm_triton, norms.block_rms_norm_ref, (bf(1, 1280, 3072, std=3), bf(3072, std=0.2), s)),
        ("block_rms_norm", norms.block_rms_norm_triton, norms.block_rms_norm_ref, (bf(1, 8740, 3072, std=3), bf(3072, std=0.2), s)),
        ("tap_norm", norms.tap_norm_triton, norms.tap_norm_ref, (bf(1, 3276, 3072, std=3), bf(3072, std=0.2, mean=1))),
        ("adaln_norm", norms.adaln_norm_triton, norms.adaln_norm_ref, (bf(1, 30, 1024, std=2), bf(1, 30, 1024, std=0.3))),
        ("adaln_norm", norms.adaln_norm_triton, norms.adaln_norm_ref, (bf(1, 15, 1024, std=2), bf(1, 15, 1024, std=0.3))),
        ("expert_rms_norm", norms.expert_rms_norm_triton, norms.expert_rms_norm_ref, (bf(1, 16, 30, 64, std=2),)),
        ("expert_rms_norm", norms.expert_rms_norm_triton, norms.expert_rms_norm_ref, (bf(1, 16, 3464, 64, std=2),)),
    ]
    for name, fast, ref_fn, args in norm_cases:
        out, ref, again = fast(*args), ref_fn(*args), fast(*args)
        check(torch.equal(out, ref) and torch.equal(out, again),
              f"a. {name} triton vs reference {tuple(args[0].shape)}: bitwise equal ({ops.compare(out, ref)}); repeat bitwise equal")
    # block_rms_norm "cuda" (kernels/row_norm.py, branch 108) == triton == reference at the served row counts, a
    # row-strided view, rows at subnormal scales and a subnormal-producing s; repeat bitwise equal
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import row_norm as _rnc
    lw_c = bf(3072, std=0.2)
    for rows in (1092, 1279, 1288, 2184, 2371, 3463, 3472, 4372, 8744, 17480):
        xc = bf(1, rows, 3072, std=3)
        out, tri, ref = norms.block_rms_norm_cuda(xc, lw_c, s), norms.block_rms_norm_triton(xc, lw_c, s), \
            norms.block_rms_norm_ref(xc, lw_c, s)
        covered = _rnc.block_rms_norm(xc, lw_c, s) is not None
        check(covered == (rows < _rnc.BRN_MAX_ROWS) and torch.equal(out, tri) and torch.equal(out, ref)
              and torch.equal(out, norms.block_rms_norm_cuda(xc, lw_c, s)),
              f"a. block_rms_norm cuda == triton == reference (bitwise), rows={rows} (CUDA kernel: {covered}); "
              "repeat bitwise equal")
    xw = bf(1, 700, 3072 + 64, std=3)[..., 64:]
    check(torch.equal(norms.block_rms_norm_cuda(xw, lw_c, s), norms.block_rms_norm_ref(xw, lw_c, s)),
          "a. block_rms_norm cuda == reference (bitwise) on a row-strided view")
    xt = torch.cat([bf(1, 8, 3072, std=2.0 ** -e) for e in (0, 64, 120, 126, 128, 131, 133)], dim=1)
    for sv in (s, torch.tensor(2.0 ** -125, dtype=torch.bfloat16, device=device)):
        check(torch.equal(norms.block_rms_norm_cuda(xt, lw_c, sv), norms.block_rms_norm_ref(xt, lw_c, sv)),
              f"a. block_rms_norm cuda == reference (bitwise), rows at subnormal scales, s={float(sv):.3g}")

    # the action expert's residual add fused into the next AdaLN (adaln_residual_norm) at Q = 15 / 30, incl.
    # +-0 / subnormal / inf operands, bitwise vs the reference and vs main's eager add + adaln_norm triton; and
    # tap_norm of a tap's frame rows read in place in the expert order (tap_norm_frames) vs the reference and
    # vs main's cat + tap_norm triton, at the served first / later / unguided rows
    special = torch.tensor([0.0, -0.0, 1e-39, -1e-39, 5e-41, float("inf"), -float("inf"), 3e38],
                           device=device).to(torch.bfloat16)
    for q in (15, 30):
        for kind in ("normal", "special"):
            xa, da, sa = bf(1, q, 1024, std=2), bf(1, q, 1024), bf(1, q, 1024, std=0.3)
            if kind == "special":
                pick = torch.randint(0, special.numel(), (1, q, 1024), generator=g).to(device)
                sel = (torch.rand(1, q, 1024, generator=g) < 0.3).to(device)
                xa = torch.where(sel, special[pick], xa)
                da = torch.where(sel.flip(-1), -special[pick.flip(-1)], da)
                xa[0, 0], da[0, 0] = 1e-39, 1e-39
            got, again = norms.adaln_residual_norm_triton(xa, da, sa), norms.adaln_residual_norm_triton(xa, da, sa)
            ref = norms.adaln_residual_norm_ref(xa, da, sa)
            xm = xa + da
            main_h = norms.adaln_norm_triton(xm, sa)
            bits = lambda a, b: torch.equal(a.view(torch.int16), b.view(torch.int16))  # noqa: E731
            nan_ok = lambda a, b: bool(torch.equal(a.isnan(), b.isnan())) and bits(a.nan_to_num(), b.nan_to_num())  # noqa: E731
            check(bits(got[0], ref[0]) and bits(got[0], xm) and bits(got[1], main_h) and nan_ok(got[1], ref[1])
                  and bits(got[0], again[0]) and bits(got[1], again[1]),
                  f"a. adaln_residual_norm triton == main's add + adaln_norm (bitwise) == reference, Q={q} {kind}; "
                  "repeat bitwise equal")
    for name, (G, nn_, nc) in (("first", (188, 1092, 0)), ("later", (188, 2184, 1092)),
                               ("later unguided", (187, 2184, 1092))):
        tap = bf(1, G + nn_ + nc, 3072, std=3)
        tw = bf(3072, std=0.2, mean=1)
        tap0 = tap.clone()
        got, again = norms.tap_norm_frames_triton(tap, tw, G, nn_, nc), norms.tap_norm_frames_triton(tap, tw, G, nn_, nc)
        ref = norms.tap_norm_frames_ref(tap, tw, G, nn_, nc)
        main_o = norms.tap_norm_triton(torch.cat([tap[:, G + nn_:G + nn_ + nc], tap[:, G:G + nn_]], dim=1), tw)
        check(torch.equal(got, ref) and torch.equal(got, main_o) and torch.equal(got, again) and torch.equal(tap, tap0),
              f"a. tap_norm_frames triton == reference == main's cat + tap_norm (bitwise), {name} G={G} "
              f"noised={nn_} clean={nc}; repeat bitwise equal; tap unmodified")
        if nc:
            # idea 148, the encoder's live window [G | noised rows n_dead.. | clean]: a zero segment of n_dead
            # rows (dead span > 0), every row == the reference with real zero rows; every live row == main's
            # tap_norm_frames of the whole tap; the dead rows exactly zero
            nd = nn_ - 1092
            live = torch.cat([tap[:, :G], tap[:, G + nd:]], dim=1).contiguous()
            live0 = live.clone()
            got_l = norms.tap_norm_frames_triton(live, tw, G, nn_, nc, nd)
            again_l = norms.tap_norm_frames_triton(live, tw, G, nn_, nc, nd)
            ref_l = norms.tap_norm_frames_ref(live, tw, G, nn_, nc, nd)
            zeroed = tap.clone()
            zeroed[:, G:G + nd] = 0
            ref_z = norms.tap_norm_ref(torch.cat([zeroed[:, G + nn_:G + nn_ + nc], zeroed[:, G:G + nn_]], dim=1), tw)
            rows_live = torch.cat([torch.arange(nc), torch.arange(nc + nd, nc + nn_)]).to(device)
            check(torch.equal(got_l, ref_l) and torch.equal(got_l, ref_z) and torch.equal(got_l, again_l)
                  and torch.equal(got_l.index_select(1, rows_live), got.index_select(1, rows_live))
                  and not got_l[:, nc:nc + nd].any() and torch.equal(live, live0),
                  f"a. tap_norm_frames triton with a zero segment (idea 148 live window, n_dead={nd}) == reference "
                  f"with real zero rows (bitwise, every row), live rows == the whole tap's, dead rows zero, {name} "
                  f"G={G}; repeat bitwise equal; tap unmodified")
            # idea 216 (PRAXIS_EXPERT_LIVE_KV): the compact form without the zero segment == the reference's
            # compact form == the full form's live rows (bitwise), repeat bitwise equal, tap unmodified
            got_c = norms.tap_norm_frames_triton(live, tw, G, nn_, nc, nd, True)
            again_c = norms.tap_norm_frames_triton(live, tw, G, nn_, nc, nd, True)
            ref_c = norms.tap_norm_frames_ref(live, tw, G, nn_, nc, nd, True)
            check(got_c.shape == (1, nc + nn_ - nd, 3072) and torch.equal(got_c, ref_c)
                  and torch.equal(got_c, got_l.index_select(1, rows_live)) and torch.equal(got_c, again_c)
                  and torch.equal(live, live0),
                  f"a. tap_norm_frames triton compact (idea 216, n_dead={nd}) == reference compact == the full "
                  f"form's live rows (bitwise), {name} G={G}; repeat bitwise equal; tap unmodified")

    # residual stream (kernels/residual_norm.py), both lockstep passes in one launch, at the served row
    # counts: add_block_rms_norm (attention residual + ln_out; a dense block's add + the next ln_in) and
    # decoder_block_entry ([add] + modulate + ln_in) bitwise vs their references and vs main's eager
    # composition (torch add / decoder_block_modulation triton, then block_rms_norm triton)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import modulate as mods
    for name, sizes in (("encoder first", (1288, 1279)), ("encoder later", (3472, 3463)),
                        ("decoder first", (4372, 4372)), ("decoder later", (8740, 8740))):
        xs = [bf(1, n, 3072, std=3) for n in sizes]
        ds_ = [bf(1, n, 3072) for n in sizes]
        lw = bf(3072, std=0.2)
        out = norms.add_block_rms_norm_triton(xs, ds_, lw, s)
        ref = norms.add_block_rms_norm_ref(xs, ds_, lw, s)
        mains = [x + d for x, d in zip(xs, ds_)]
        main = (torch.cat(mains, dim=1), torch.cat([norms.block_rms_norm_triton(m, lw, s) for m in mains], dim=1))
        again = norms.add_block_rms_norm_triton(xs, ds_, lw, s)
        check(all(torch.equal(a, b) and torch.equal(a, c) and torch.equal(a, e) for a, b, c, e in zip(out, ref, main, again)),
              f"a. add_block_rms_norm triton == reference == main's add + block_rms_norm (bitwise), {name} {sizes}; "
              "repeat bitwise equal")
        # "cuda" (kernels/row_norm.py, branch 108): the CUDA kernel serves it, bitwise triton; also one sequence
        cu = norms.add_block_rms_norm_cuda(xs, ds_, lw, s)
        cu1 = norms.add_block_rms_norm_cuda(xs[1:], ds_[1:], lw, s)
        check(norms._cuda_kernels().residual_norm(xs, lw, s, ds=ds_) is not None and all(torch.equal(a, b) for a, b in zip(cu, out))
              and all(torch.equal(a, b) for a, b in zip(cu1, norms.add_block_rms_norm_triton(xs[1:], ds_[1:], lw, s))),
              f"a. add_block_rms_norm cuda == triton (bitwise), {name} {sizes} and its second sequence alone")
        del xs, ds_, out, ref, main, again, mains, cu, cu1
    for name, k in (("first", 1), ("later", 2)):
        nd = 4 + k * 6 * 14 * 52
        cond = [bf(1, 6 * k, 7, 26, 3072) for _ in range(2)]
        mw, mb = bf(6144, 3072, std=3072 ** -0.5), bf(6144, std=0.1)
        rows = [mods.decoder_mod_rows_ref(c, [mw], [mb])[0] for c in cond]
        lw = bf(3072, std=0.2)
        for shared in (True, False):
            xs = [bf(1, nd, 3072, std=3)] * 2 if shared else [bf(1, nd, 3072, std=3) for _ in range(2)]
            for ds_ in (None, [bf(1, nd, 3072) for _ in range(2)]):
                out = mods.decoder_block_entry_triton(xs, cond, mw, mb, 4, (2, 2), lw, s, rows=rows, ds=ds_)
                ref = mods.decoder_block_entry_ref(xs, cond, mw, mb, 4, (2, 2), lw, s, rows=rows, ds=ds_)
                xin = xs if ds_ is None else [x + d for x, d in zip(xs, ds_)]
                xm = [mods.decoder_block_modulation_triton(x, c, mw, mb, 4, (2, 2), rows=r) for x, c, r in zip(xin, cond, rows)]
                main = (torch.cat(xm, dim=1), torch.cat([norms.block_rms_norm_triton(m, lw, s) for m in xm], dim=1))
                again = mods.decoder_block_entry_triton(xs, cond, mw, mb, 4, (2, 2), lw, s, rows=rows, ds=ds_)
                check(all(torch.equal(a, b) and torch.equal(a, c) and torch.equal(a, e)
                          for a, b, c, e in zip(out, ref, main, again)),
                      f"a. decoder_block_entry triton == reference == main's [add +] modulation + block_rms_norm (bitwise), "
                      f"decoder {name} N={nd}, {'shared x' if shared else 'two x'}, {'no add' if ds_ is None else 'add'}; "
                      "repeat bitwise equal")
                cu = mods.decoder_block_entry_cuda(xs, cond, mw, mb, 4, (2, 2), lw, s, rows=rows, ds=ds_)
                check(all(torch.equal(a, b) for a, b in zip(cu, out)),
                      f"a. decoder_block_entry cuda == triton (bitwise), decoder {name} N={nd}, "
                      f"{'shared x' if shared else 'two x'}, {'no add' if ds_ is None else 'add'}")
                del out, ref, main, again, xm, xin, cu

    # action expert q / k rope + rms_norm at the served shapes (16 heads of 64; cross k a strided view of
    # to_kv's output over KV encoder rows; Q expert tokens): the fused kernel is bitwise equal
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.expert_rope_norm import expert_qk_rope_norm_ref, expert_qk_rope_norm_triton
    ert = RotaryTable(dim=64, effective_dim=64, base=26_000_000, table_size=1_000_000)
    for name, kv, nq in (("first", 1288, 15), ("later", 3472, 30), ("later unguided", 3463, 30), ("odd", 1279, 31)):
        q = (torch.randn(1, nq, 1024, generator=g) * 2).to(device, torch.bfloat16)
        k = (torch.randn(1, kv, 2048, generator=g) * 2).to(device, torch.bfloat16).chunk(2, dim=-1)[0]
        qt = ert(torch.randint(0, 50_000_000, (1, nq), generator=g).to(device))
        kt = ert(torch.randint(0, 50_000_000, (1, kv), generator=g).to(device))
        out, ref = expert_qk_rope_norm_triton(q, k, qt, kt, 16, 64), expert_qk_rope_norm_ref(q, k, qt, kt, 16, 64)
        again = expert_qk_rope_norm_triton(q, k, qt, kt, 16, 64)
        check(all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(out, ref, again)),
              f"a. expert_qk_rope_norm triton == reference bitwise, {name} KV={kv} Q={nq}; repeat bitwise equal")

    # action expert attention "triton" (split-KV, fixed-order merge) vs the SDPA reference at the served
    # shapes with the real masks (16 heads of 64; q, k head-major contiguous, v a head view of to_kv's
    # second half): reordered (cos > 0.9999, rel_l2 < 1e-2), 20 repeats bitwise equal
    if device.type == "cuda":
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.expert_layout import expert_cross_mask, expert_query_chunks, expert_self_mask
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_attention import expert_attention_ref, expert_attention_triton
        for name, clean, noised in (("first", 0, 6), ("later", 6, 12)):
            qc = expert_query_chunks(num_action_tokens=noised, num_future=8, chunk_size=6, device=device)
            cm = expert_cross_mask(query_chunks=qc, chunk_size=6, num_global=196, num_clean_frames=clean,
                                   num_noised_frames=noised, tokens_per_frame=182, include_noised=True)
            nq, kv = cm.shape
            for kind, m, n in (("cross", cm, kv), ("self", expert_self_mask(query_chunks=qc), nq)):
                q = torch.randn(1, 16, nq, 64, generator=g).to(device, torch.bfloat16)
                k = torch.randn(1, 16, n, 64, generator=g).to(device, torch.bfloat16)
                v = torch.randn(1, n, 2048, generator=g).to(device, torch.bfloat16)[..., 1024:]
                v = v.view(1, n, 16, 64).transpose(1, 2)
                out, ref = expert_attention_triton(q, k, v, m), expert_attention_ref(q, k, v, m)
                d = ops.compare(out, ref)
                rep = all(torch.equal(expert_attention_triton(q, k, v, m), out) for _ in range(20))
                check(d.cosine > 0.9999 and d.rel_l2 < 1e-2 and rep,
                      f"a. expert_attention triton vs reference, {name} {kind} Q={nq} KV={n} ({d}); 20 repeats bitwise equal")

    # routed experts at the checkpoint's widths: 128 experts, top 8, C 3072, H 1280 (one layer's banks)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import (pack_banks, route_sigmoid_topk, routed_experts, routed_experts_flashinfer,
                                        routed_experts_triton)
    E, C, H, K = 128, 3072, 1280, 8
    gate_up = (torch.randn(E, C, 2 * H, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    down = (torch.randn(E, H, C, generator=g) * H ** -0.5).to(device, torch.bfloat16)
    fc1, fc2 = pack_banks(gate_up, down)
    del gate_up, down
    router = (torch.randn(E, C, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    bias = (torch.randn(E, generator=g) * 0.01).to(device)
    # the GPU profile's pinned tactics (settings/rtx_pro_6000.py) must equal FlashInfer's default bitwise
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import moe_tactics
    saved = settings.snapshot()
    pinned = settings.load_profile("rtx_pro_6000")["PRAXIS_MOE_TACTICS"]
    # T: the served first-call / later-call encoder and decoder token counts, plus two off-table sizes
    for T in (1252, 1280, 3464, 4372, 4800, 8740):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ids, w = route_sigmoid_topk(x, router, bias, K)
        w = w.float() * 2.5
        try:
            settings.apply({"PRAXIS_MOE_TACTICS": {}})
            default = routed_experts_flashinfer(x, ids, w, fc1, fc2)
            settings.apply({"PRAXIS_MOE_TACTICS": pinned})
            out, ref = routed_experts_flashinfer(x, ids, w, fc1, fc2), routed_experts(x, ids, w, fc1, fc2)
            again = routed_experts_flashinfer(x, ids, w, fc1, fc2)
            pid = moe_tactics(T)
        finally:
            settings.apply(saved)
        d = ops.compare(out, ref)
        check(d.cosine > 0.9999 and torch.equal(out, again) and torch.equal(out, default),
              f"a. moe_experts flashinfer (tactics {pid}) vs reference, T={T} ({d}); repeat and default "
              "tactic bitwise equal")
    # triton (served): the served token counts (first call encoder / decoder, later call encoder /
    # decoder), skewed routing as served (one hot expert) and the router's, with the shared-expert residual
    # (+ the batched-guidance T with their own config buckets: first call encoder 2567, later call 6935)
    for T in (1279, 1280, 3463, 3464, 4372, 8740, 2567, 6935):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ids, w = route_sigmoid_topk(x, router, bias, K)
        if T % 2 == 0 or T in (2567, 6935):   # served routing is skewed: most tokens share one expert
            hot = (torch.rand(T, generator=g).to(device) < 0.8) & ~(ids == 7).any(-1)
            ids[hot, 0] = 7
        w = w.float() * 2.5
        res = (torch.randn(T, C, generator=g) * 0.05).to(device, torch.bfloat16)
        ref = routed_experts(x, ids, w, fc1, fc2, res)
        main = routed_experts_flashinfer(x, ids, w, fc1, fc2, res)
        out = routed_experts_triton(x, ids, w, fc1, fc2, res)
        again = routed_experts_triton(x, ids, w, fc1, fc2, res)
        d, dm = ops.compare(out, ref), ops.compare(main, ref)
        check(d.cosine > 0.9999 and d.rel_l2 <= max(dm.rel_l2, 1e-3) and torch.equal(out, again),
              f"a. moe_experts triton (+ shared residual) vs reference, T={T} ({d}; flashinfer {dm}); "
              "repeat bitwise equal")
    # PRAXIS_BATCH_GUIDANCE: one routed-experts call over the guided + unguided passes' tokens (the
    # batched T, its own config) == the two separate calls bitwise, residual included; and
    # moe_feed_forward_many (serving ops) == moe_feed_forward per set
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.moe_triton import pick_config
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import moe_feed_forward, moe_feed_forward_many
    sh_gu = (torch.randn(C, 2 * H, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    sh_down = (torch.randn(H, C, generator=g) * H ** -0.5).to(device, torch.bfloat16)
    kw = dict(router_weight=router, expert_bias=bias, fc1=fc1, fc2=fc2, shared_gate_up=sh_gu,
              shared_down=sh_down, top_k=K, routed_scaling_factor=2.5)
    for sizes in ((1280, 1279), (4372, 4372), (3464, 3463), (8740, 8740), (1288, 1279), (3472, 3463)):
        sets = [torch.randn(t, C, generator=g).to(device, torch.bfloat16) for t in sizes]
        routes = []
        for x in sets:
            ids, w = route_sigmoid_topk(x, router, bias, K)
            hot = (torch.rand(x.shape[0], generator=g).to(device) < 0.8) & ~(ids == 7).any(-1)
            ids[hot, 0] = 7   # served routing is skewed
            routes.append((ids, w.float() * 2.5))
        res = [(torch.randn(t, C, generator=g) * 0.05).to(device, torch.bfloat16) for t in sizes]
        sep = [routed_experts_triton(x, i, w, fc1, fc2, r) for x, (i, w), r in zip(sets, routes, res)]
        joint = routed_experts_triton(torch.cat(sets), torch.cat([i for i, _ in routes]),
                                      torch.cat([w for _, w in routes]), fc1, fc2, torch.cat(res))
        # skip (the block's residual stream): the finalize's third add == the eager x + out, and
        # moe_feed_forward_many(skip=) == per-set moe_feed_forward plus the add (TransformerBlock.forward)
        skip = torch.randn(sum(sizes), C, generator=g).to(device, torch.bfloat16)
        skip0 = skip.clone()
        joint_skip = routed_experts_triton(torch.cat(sets), torch.cat([i for i, _ in routes]),
                                           torch.cat([w for _, w in routes]), fc1, fc2, torch.cat(res), skip=skip)
        select_all("serving")
        ffn_sep = [moe_feed_forward(x, **kw) for x in sets]
        ffn_many = moe_feed_forward_many(torch.cat(sets), list(sizes), **kw)
        ffn_skip = moe_feed_forward_many(torch.cat(sets), list(sizes), skip=skip, **kw)
        select_all(None)
        cfgs = [pick_config("fc1", sum(sizes)), pick_config("fc1", sizes[0])]
        check(torch.equal(joint, torch.cat(sep)) and all(torch.equal(a, b) for a, b in zip(ffn_many, ffn_sep)),
              f"a. moe_experts triton at the batched T={sum(sizes)} (fc1 config {cfgs[0]}) == the two calls at "
              f"T={sizes} (fc1 config {cfgs[1]}) bitwise, residual included; moe_feed_forward_many == per set")
        check(torch.equal(joint_skip, skip + torch.cat(sep))
              and all(torch.equal(a, s + b) for a, s, b in zip(ffn_skip, skip.split(list(sizes)), ffn_sep))
              and torch.equal(skip, skip0),
              f"a. moe_experts triton skip= == eager skip + out, moe_feed_forward_many(skip=) == per-set "
              f"moe_feed_forward + the block's add bitwise, T={sizes}; skip unchanged")
    # cuda (served): the CUDA grouped GEMMs == the triton impl bitwise at every served T (per pass 1279 /
    # 1288 / 3463 / 3472 / 4372 / 8740, batched 2567 / 6935 / 8744 / 17480), fed by the fused route (int32
    # ids, scaled fp32 weights) with skewed routing, residual x skip on / off, repeats bitwise; the
    # batched call == the two per-pass calls; moe_feed_forward_many(skip=) on cuda == per-set
    # moe_feed_forward (triton) + the block's eager add
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import route_fused_raw as _route_fused_raw
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import routed_experts_cuda
    # (+ idea moe/79's tile order: per pass 2184 / 2371 / 2372 and batched 4368 / 4743, where the order
    # kernel merges the hot expert's tiles with the single-tile experts')
    for sizes in ((1288, 1279), (3472, 3463), (4372, 4372), (8740, 8740), (2372, 2371), (2184, 2184)):
        sets = [torch.randn(t, C, generator=g).to(device, torch.bfloat16) for t in sizes]
        routes = []
        for x in sets:
            ids32, _, _, w, _ = _route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True)
            hot = (torch.rand(x.shape[0], generator=g).to(device) < 0.8) & ~(ids32 == 7).any(-1)
            ids32[hot, 0] = 7   # served routing is skewed
            routes.append((ids32, w))
        res = [(torch.randn(t, C, generator=g) * 0.05).to(device, torch.bfloat16) for t in sizes]
        xb, ib = torch.cat(sets), torch.cat([i for i, _ in routes])
        wb, rb = torch.cat([w for _, w in routes]), torch.cat(res)
        skip = torch.randn(sum(sizes), C, generator=g).to(device, torch.bfloat16)
        skips = list(skip.split(list(sizes)))
        snap = [t.clone() for t in (xb, ib, wb, rb, skip)]
        ok, bad = True, []
        for name, x, i, w, r, s in (("pass", sets[1], routes[1][0], routes[1][1], res[1], skips[1]),
                                    ("batched", xb, ib, wb, rb, skip)):
            for rr in (None, r):
                for ss in (None, s):
                    out = routed_experts_cuda(x, i, w, fc1, fc2, rr, ss)
                    eq = (torch.equal(out, routed_experts_triton(x, i, w, fc1, fc2, rr, ss))
                          and torch.equal(out, routed_experts_cuda(x, i, w, fc1, fc2, rr, ss)))
                    ok &= eq
                    if not eq:
                        bad.append((name, rr is not None, ss is not None))
        sep = [routed_experts_cuda(x, i, w, fc1, fc2, r) for x, (i, w), r in zip(sets, routes, res)]
        joint = routed_experts_cuda(xb, ib, wb, fc1, fc2, rb)
        ref = routed_experts(sets[1], routes[1][0].long(), routes[1][1], fc1, fc2, res[1])
        d = ops.compare(sep[1], ref)
        unchanged = all(torch.equal(a, b) for a, b in zip(snap, (xb, ib, wb, rb, skip)))
        check(ok and torch.equal(joint, torch.cat(sep)) and d.cosine > 0.9999 and unchanged,
              f"a. moe_experts cuda == triton bitwise at T={sizes[1]} and the batched T={sum(sizes)}, residual x "
              f"skip on/off, repeats bitwise (bad {bad}); batched == the two calls at T={sizes} bitwise; inputs "
              f"unchanged (vs reference at T={sizes[1]}: {d})")
        select_all("serving")
        ops.select({"praxis.moe_experts": "triton"})
        ffn_sep = [moe_feed_forward(x, **kw) for x in sets]
        ops.select({"praxis.moe_experts": "cuda"})
        ffn_skip = moe_feed_forward_many(xb, list(sizes), skip=skip, **kw)
        ffn_many = moe_feed_forward_many(xb, list(sizes), **kw)
        select_all(None)
        check(all(torch.equal(a, s + b) for a, s, b in zip(ffn_skip, skips, ffn_sep))
              and all(torch.equal(a, b) for a, b in zip(ffn_many, ffn_sep)),
              f"a. moe_feed_forward_many(skip=) with moe_experts cuda == per-set moe_feed_forward (triton) + the "
              f"block's add bitwise, and without skip == per set, T={sizes}")
    # cuda fc2 + fused finalize (last-arrival reduction in fc2's epilogue, moe_cuda.FUSED_T): fused ==
    # unfused (fc2 + main's Triton finalize) bitwise at the served T (per pass 1279 / 2184 / 3463 / 3464 /
    # 4372 / 4743, batched 2567 / 6935 / 8744 / 17480), skewed routing from the fused route, residual x skip
    # on / off, 3 repeats bitwise (each call zeroes a fresh arrival buffer), inputs unchanged; the dispatch
    # takes the fused path exactly for T in FUSED_T
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import moe_cuda
    for T in (1279, 2184, 2567, 3463, 3464, 4372, 4743, 6935, 8744, 17480):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ids32, _, _, w, _ = _route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True)
        hot = (torch.rand(T, generator=g).to(device) < 0.8) & ~(ids32 == 7).any(-1)
        ids32[hot, 0] = 7
        r = (torch.randn(T, C, generator=g) * 0.05).to(device, torch.bfloat16)
        s = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        snap = [t.clone() for t in (x, ids32, w, r, s)]
        ok, bad = True, []
        for rr in (None, r):
            for ss in (None, s):
                base = moe_cuda.moe_experts(x, ids32, w, fc1, fc2, rr, skip=ss, fused=False)
                outs = [moe_cuda.moe_experts(x, ids32, w, fc1, fc2, rr, skip=ss, fused=True) for _ in range(3)]
                served = routed_experts_cuda(x, ids32, w, fc1, fc2, rr, ss)
                eq = all(torch.equal(o, base) for o in outs) and torch.equal(served, base)
                ok &= eq
                if not eq:
                    bad.append((rr is not None, ss is not None))
        unchanged = all(torch.equal(a, b) for a, b in zip(snap, (x, ids32, w, r, s)))
        check(ok and unchanged,
              f"a. moe_experts cuda fused fc2+finalize (served here: {moe_cuda.use_fused(T)}) == fc2 + finalize "
              f"bitwise at T={T}, residual x skip on/off, 3 repeats (bad {bad}); inputs unchanged")
    # moe_triton's align (_hist / _pad_start / _scatter) and finalize kernels launch through FastKernel
    # (kernels/launch.py): served moe_experts (cuda) with the cached launches == the JIT launcher
    # (launch.set_enabled(False)) bitwise at the served T (below FUSED_T: separate finalize; above: fused),
    # skewed and uniform routing, residual x skip on / off; every cached launch verified (set_verify, on
    # for the whole run) and counted
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import launch as _launch
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import moe_triton as _mt
    fks = (_mt._HIST, _mt._PAD_START, _mt._SCATTER, _mt._FINALIZE)
    for T in (1092, 1279, 2184, 2567, 3464, 4743, 6935, 8744, 17480):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ids32, _, _, w, _ = _route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True)
        skewed = ids32.clone()
        hot = (torch.rand(T, generator=g).to(device) < 0.8) & ~(skewed == 7).any(-1)
        skewed[hot, 0] = 7
        r = (torch.randn(T, C, generator=g) * 0.05).to(device, torch.bfloat16)
        s = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ok, bad = True, []
        n0 = [fk.n_fast for fk in fks]
        for rname, ii in (("uniform", ids32), ("skewed", skewed)):
            for rr in (None, r):
                for ss in (None, s):
                    _launch.set_enabled(False)
                    jit = routed_experts_cuda(x, ii, w, fc1, fc2, rr, ss)
                    _launch.set_enabled(True)
                    fast = [routed_experts_cuda(x, ii, w, fc1, fc2, rr, ss) for _ in range(2)]
                    eq = all(torch.equal(o, jit) for o in fast)
                    ok &= eq
                    if not eq:
                        bad.append((rname, rr is not None, ss is not None))
        nf = [fk.n_fast - a for fk, a in zip(fks, n0)]
        # 16 calls with FastKernel on per T, at least one of each (the first per specialization may take the JIT)
        fin_expected = not moe_cuda.use_fused(T)
        counted = nf[0] >= 14 and nf[1] >= 14 and nf[2] >= 14 and ((nf[3] >= 12) if fin_expected else nf[3] == 0)
        check(ok and counted,
              f"a. moe_experts cuda with FastKernel align/finalize launches == JIT launches bitwise at T={T} "
              f"(fused {moe_cuda.use_fused(T)}), uniform + skewed routing, residual x skip on/off (bad {bad}); "
              f"cached launches hist/pad/scatter/finalize {nf}, verified")
    # cuda over the lossless 12-bit encoded fc1 (kernels/moe_enc.py, csrc/moe_gemm_enc.cu; idea 123): the copy
    # decodes to every element of fc1 bitwise (verify), a one-byte corruption fails the proof; moe_experts cuda
    # with PRAXIS_MOE_ENCODED_BANKS on == off (main's bf16 fc1) bitwise at the served T (the row-cache step 2
    # 1092 / 2184, per pass 1279 / 1288 / 3463 / 3464, batched 2567 / 4368, and 4743 / 6935 outside the encoded
    # range), uniform and skewed routing from the fused route (moe_gemm.cu's tile order), residual x skip on /
    # off, 3 repeats; the batched calls == the per-pass calls
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import moe_enc
    saved_enc = settings.snapshot()
    bank, why = moe_enc.encode_bank(fc1)
    proof = bank is not None and moe_enc.verify(bank, fc1) == 0
    if bank is not None:
        bank.enc.view(-1)[100] ^= 0x01
        caught = moe_enc.verify(bank, fc1) > 0
        bank.enc.view(-1)[100] ^= 0x01
        check(proof and caught and moe_enc.verify(bank, fc1) == 0,
              f"a. encoded fc1 (base {bank.base}, max {bank.max_exc} exceptions per tile): lossless over all "
              f"{fc1.numel()} elements; a one-byte corruption fails the proof ({caught})")
        moe_enc.register(fc1, bank)
        settings.apply({"PRAXIS_MOE_ENCODED_T": ((0, 4095),)})
        for T in (1092, 1279, 1288, 2184, 2567, 3463, 3464, 4368, 4743, 6935):
            x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
            ids32, _, _, w, _ = _route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True)
            skewed = ids32.clone()
            hot = (torch.rand(T, generator=g).to(device) < 0.8) & ~(skewed == 7).any(-1)
            skewed[hot, 0] = 7
            r = (torch.randn(T, C, generator=g) * 0.05).to(device, torch.bfloat16)
            s = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
            ok, bad = True, []
            for rname, ii in (("uniform", ids32), ("skewed", skewed)):
                for rr in (None, r):
                    for ss in (None, s):
                        settings.apply({"PRAXIS_MOE_ENCODED_BANKS": False})
                        base = routed_experts_cuda(x, ii, w, fc1, fc2, rr, ss)
                        settings.apply({"PRAXIS_MOE_ENCODED_BANKS": True})
                        outs = [routed_experts_cuda(x, ii, w, fc1, fc2, rr, ss) for _ in range(3)]
                        eq = all(torch.equal(o, base) for o in outs)
                        ok &= eq
                        if not eq:
                            bad.append((rname, rr is not None, ss is not None))
            torch.cuda.synchronize(device)
            check(ok, f"a. moe_experts cuda with the encoded fc1 (used here: {moe_enc.in_range(T)}) == the bf16 "
                      f"fc1 bitwise at T={T}, uniform + skewed routing, residual x skip on/off, 3 repeats (bad {bad})")
        settings.apply({"PRAXIS_MOE_ENCODED_BANKS": True})
        for sizes in ((1288, 1279), (1092, 1092), (2184, 2184)):
            sets = [torch.randn(t, C, generator=g).to(device, torch.bfloat16) for t in sizes]
            routes = [_route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True) for x in sets]
            sep = [routed_experts_cuda(x, rt[0], rt[3], fc1, fc2) for x, rt in zip(sets, routes)]
            joint = routed_experts_cuda(torch.cat(sets), torch.cat([rt[0] for rt in routes]),
                                        torch.cat([rt[3] for rt in routes]), fc1, fc2)
            check(torch.equal(joint, torch.cat(sep)),
                  f"a. moe_experts cuda with the encoded fc1: the batched T={sum(sizes)} == the calls at T={sizes} "
                  f"bitwise")
        # fc2 PDL-launched behind an EARLY fc1 (PRAXIS_MOE_FC2_EARLY; idea 149): moe_experts cuda with each join
        # mode == main's launches (early=False) bitwise, the encoded fc1 on / off, fused / split fc2, residual x
        # skip on / off, skewed routing; every live tile's ready counter == fc1's num_n, padded ones 0
        for T in (1092, 2184, 2567, 4368, 6935):
            x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
            ids32, _, _, w, _ = _route_fused_raw(x, router, bias, scale=2.5, want_ref=False, want_scaled=True)
            hot = (torch.rand(T, generator=g).to(device) < 0.8) & ~(ids32 == 7).any(-1)
            ids32[hot, 0] = 7
            r = (torch.randn(T, C, generator=g) * 0.05).to(device, torch.bfloat16)
            s = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
            tinfo = moe_cuda.prepare(ids32, fc1.shape[0])[2]
            num_n = fc1.shape[1] // 2 // 128
            ok, bad = True, []
            for enc_on in (True, False):
                settings.apply({"PRAXIS_MOE_ENCODED_BANKS": enc_on})
                for fused in (None, False):
                    for rr in (None, r):
                        for ss in (None, s):
                            base = moe_cuda.moe_experts(x, ids32, w, fc1, fc2, rr, skip=ss, fused=fused, early=False)
                            for join in ("fc1", "fc2"):
                                o = moe_cuda.moe_experts(x, ids32, w, fc1, fc2, rr, skip=ss, fused=fused, early=join)
                                ready = moe_cuda.moe_experts.last_ready
                                eq = (torch.equal(o, base) and bool((ready[tinfo >= 0] == num_n).all())
                                      and bool((ready[tinfo < 0] == 0).all()))
                                ok &= eq
                                if not eq:
                                    bad.append((enc_on, fused, join, rr is not None, ss is not None))
            settings.apply({"PRAXIS_MOE_ENCODED_BANKS": True})
            check(ok, f"a. moe_experts cuda with fc2 PDL-launched behind the EARLY fc1 (join fc1 / fc2) == main's "
                      f"launches bitwise at T={T}, encoded fc1 on/off, fused/split, residual x skip on/off, ready "
                      f"counters full (bad {bad})")
        moe_enc.unregister(fc1)
        del bank
    else:
        check(False, f"a. encoded fc1: the synthetic bank was refused ({why})")
    settings.apply(saved_enc)
    torch.cuda.empty_cache()
    # cuda takes the fused route (route_for_experts / _route_many list "cuda" beside flashinfer / triton):
    # at the batched T 2567 / 6935 / 8744 / 17480 the one fused router call's int32 ids and scaled fp32
    # weights == the unfused route (per-set praxis.moe_route + float() * scale, and the reference
    # route_sigmoid_topk) bitwise, and moe_experts cuda on either route gives the same bits
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import _route_many, cublas_ksplit, route_for_experts
    for sizes in ((1288, 1279), (3472, 3463), (4372, 4372), (8740, 8740)):
        sets = [torch.randn(t, C, generator=g).to(device, torch.bfloat16) for t in sizes]
        xb = torch.cat(sets)
        kss = [cublas_ksplit(t, C, torch.device(device), wait=True) for t in sizes]
        batched = isinstance(kss[0], int) and all(k == kss[0] for k in kss)
        res = (torch.randn(sum(sizes), C, generator=g) * 0.05).to(device, torch.bfloat16)
        skip = torch.randn(sum(sizes), C, generator=g).to(device, torch.bfloat16)
        select_all("serving")
        served = ops.selected("praxis.moe_experts")
        ids_f, w_f = _route_many(xb, sets, router, bias, K, 2.5)
        per = [route_for_experts(x, router, bias, K, 2.5) for x in sets]
        un = [ops.call("praxis.moe_route", x, router, bias, K) for x in sets]
        select_all(None)
        ids_u = torch.cat([i for i, _ in un])
        w_u = torch.cat([w.float() * 2.5 for _, w in un])
        rr = [route_sigmoid_topk(x, router, bias, K) for x in sets]
        ids_r = torch.cat([i for i, _ in rr])
        w_r = torch.cat([w.float() * 2.5 for _, w in rr])
        route_eq = (ids_f.dtype == torch.int32 and torch.equal(ids_f.long(), ids_u) and torch.equal(w_f, w_u)
                    and torch.equal(ids_u, ids_r) and torch.equal(w_u, w_r)
                    and torch.equal(torch.cat([i for i, _ in per]).long(), ids_u)
                    and torch.equal(torch.cat([w for _, w in per]), w_u))
        out_f = routed_experts_cuda(xb, ids_f, w_f, fc1, fc2, res, skip)
        out_u = routed_experts_cuda(xb, ids_u, w_u, fc1, fc2, res, skip)
        check(served == "cuda" and route_eq and torch.equal(out_f, out_u),
              f"a. served moe_experts {served}: fused route at T={sum(sizes)} (one batched router call: {batched}, "
              f"ksplit {kss}) == the unfused route and the reference route bitwise (ids, scaled weights), "
              f"moe_experts cuda out on both routes bitwise equal")
    del sh_gu, sh_down

    # shared expert "fused" (one-launch silu*mul) is bitwise the reference; its activation over every
    # bf16 gate pattern; the MoE layer with the serving ops is unchanged by it and repeats bitwise
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import moe_feed_forward, shared_expert, shared_expert_fused
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.silu_mul import silu_mul
    pats = torch.arange(-2 ** 15, 2 ** 15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    pats = pats[torch.isfinite(pats.float())].to(device)
    n = pats.numel() // 1280 * 1280
    gate = torch.cat([pats[:n], pats[-1280:]]).view(-1, 1280)
    up = torch.randn(gate.shape, generator=g).to(device, torch.bfloat16)
    got, want = silu_mul(torch.cat([gate, up], dim=1)), torch.nn.functional.silu(gate) * up
    check(torch.equal(got.view(torch.int16), want.view(torch.int16)),
          f"a. silu_mul == eager silu(gate) * up over all {pats.numel()} finite bf16 gates")
    # branch 108: silu_mul serves the CUDA kernel (kernels/row_norm.py); bitwise main's Triton kernel at the
    # shared expert's served T, a contiguous gu and a row-strided column view
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import row_norm as _rnc
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.silu_mul import silu_mul_triton
    saved_min = _rnc.SILU_MIN_ROWS
    _rnc.SILU_MIN_ROWS = 0
    cu_all = _rnc.silu_mul(torch.cat([gate, up], dim=1))
    _rnc.SILU_MIN_ROWS = saved_min
    check(cu_all is not None and torch.equal(cu_all.view(torch.int16), want.view(torch.int16)),
          f"a. silu_mul cuda == eager silu(gate) * up over all {pats.numel()} finite bf16 gates")
    for T in (1092, 1279, 2184, 3463, 3472, 4372, 8740):
        gu_c = (torch.randn(T, 2 * 1280 + 64, generator=g) * 2).to(device, torch.bfloat16)
        for gname, gu in (("contiguous", gu_c[:, :2560].contiguous()), ("strided", gu_c[:, 64:])):
            served = _rnc.silu_mul(gu) is not None
            _rnc.SILU_MIN_ROWS = 0   # the kernel itself at every T, then the served gate restored
            cu = _rnc.silu_mul(gu)
            _rnc.SILU_MIN_ROWS = saved_min
            check(cu is not None and served == (T >= saved_min) and torch.equal(cu, silu_mul_triton(gu))
                  and torch.equal(cu, silu_mul(gu)),
                  f"a. silu_mul cuda == triton (bitwise), T={T} {gname}; served by the CUDA kernel: {served}")
    sh_gu = (torch.randn(C, 2 * H, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    sh_down = (torch.randn(H, C, generator=g) * H ** -0.5).to(device, torch.bfloat16)
    for T in (484, 1252, 1540, 3076):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        a, b = shared_expert_fused(x, sh_gu, sh_down), shared_expert(x, sh_gu, sh_down)
        check(torch.equal(a, b), f"a. shared_expert fused == reference bitwise, T={T}")
        kw = dict(router_weight=router, expert_bias=bias, fc1=fc1, fc2=fc2, shared_gate_up=sh_gu,
                  shared_down=sh_down, top_k=K, routed_scaling_factor=2.5)
        select_all("serving")
        outs = [moe_feed_forward(x, **kw) for _ in range(3)]
        ops.select({"praxis.shared_expert": "reference"})
        unfused = moe_feed_forward(x, **kw)
        select_all(None)
        check(all(torch.equal(o, unfused) for o in outs),
              f"a. moe_feed_forward serving ops == with the reference shared expert bitwise, T={T}, 3 repeats")
    # fused router vs the reference route, bitwise, at the served token counts (first call encoder
    # unguided/guided, later call encoder unguided/guided, first/later decoder), plus torch.topk's tie
    # order (groups of 4 equal experts); the MoE layer with the serving ops equals it with the reference route
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import cublas_ksplit, route_fused_raw, route_sigmoid_topk_fused
    tied = torch.arange(E, device=device) // 4
    for T, (rw, rb) in ((1279, (router, bias)), (1288, (router, bias)), (3463, (router, bias)),
                        (3472, (router, bias)), (4372, (router, bias)), (8740, (router, bias)),
                        (3464, (router[tied].contiguous(), bias[tied].contiguous()))):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ids, w = route_sigmoid_topk(x, rw, rb, K)
        # served: the first call at a new T takes cuBLAS's logits while the split probe is in flight
        early = route_fused_raw(x, rw, rb, scale=2.5, want_ref=True, want_scaled=True)
        ks = cublas_ksplit(T, C, x.device)   # resolved: the fused split-K partials from here on
        fids, fw = route_sigmoid_topk_fused(x, rw, rb, K)
        ids32, _, _, scaled, _ = route_fused_raw(x, rw, rb, scale=2.5, want_ref=False, want_scaled=True)
        again = route_sigmoid_topk_fused(x, rw, rb, K)
        check(ks is not None and torch.equal(fids, ids) and torch.equal(fw, w) and fids.dtype == ids.dtype
              and torch.equal(ids32, ids.to(torch.int32)) and torch.equal(scaled, w.float() * 2.5)
              and torch.equal(again[0], fids) and torch.equal(again[1], fw)
              and torch.equal(early[1], ids) and torch.equal(early[2], w) and torch.equal(early[3], scaled),
              f"a. moe_route fused (split {ks}) vs reference bitwise (ids, weights, experts' int32/fp32 inputs), "
              f"T={T}; repeat and the pre-probe path equal")
        if rw is router:
            kw = dict(router_weight=router, expert_bias=bias, fc1=fc1, fc2=fc2, shared_gate_up=sh_gu,
                      shared_down=sh_down, top_k=K, routed_scaling_factor=2.5)
            select_all("serving")
            outs = [moe_feed_forward(x, **kw) for _ in range(2)]
            ops.select({"praxis.moe_route": "reference"})
            unfused = moe_feed_forward(x, **kw)
            select_all(None)
            check(all(torch.equal(o, unfused) for o in outs),
                  f"a. moe_feed_forward serving ops == with the reference route bitwise, T={T}, 2 repeats")
    # every route_partial2 tile (the served one is picked per T for speed) gives route_partial's bits
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import _route_ext, route_config
    ext = _route_ext()
    # (4372 / 8740: the decoder's splits 256 / 640, idea 206)
    for T in (1279, 1288, 3463, 4372, 8740):
        x = torch.randn(T, C, generator=g).to(device, torch.bfloat16)
        ks = cublas_ksplit(T, C, x.device)
        if ks is None:
            check(False, f"a. moe_route partials2 tiles: no cuBLAS split found at T={T}")
            continue
        base = ext.partials(x, router, ks, route_config(T, -(-C // ks)))
        bad = [cfg for cfg in range(14) if not torch.equal(ext.partials2(x, router, ks, cfg), base)]
        check(not bad, f"a. moe_route partials2 tiles 0-13 == route_partial bitwise (split {ks}), T={T}; bad {bad}")
    # the served batched-guidance layer (guided + unguided pass sizes): fused route == reference route,
    # before the split probes land (cuBLAS logits per set) and after (one router call over both sets
    # where their splits agree), with and without skip
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import moe as moe_mod
    for sizes in ((1288, 1279), (3472, 3463), (4372, 4372), (8740, 8740)):
        xs = torch.cat([torch.randn(t, C, generator=g).to(device, torch.bfloat16) for t in sizes])
        skip = torch.randn(sum(sizes), C, generator=g).to(device, torch.bfloat16)
        kw = dict(router_weight=router, expert_bias=bias, fc1=fc1, fc2=fc2, shared_gate_up=sh_gu,
                  shared_down=sh_down, top_k=K, routed_scaling_factor=2.5)
        for t in sizes:   # forget the probes: the first call below takes the pre-probe path
            moe_mod._KSPLIT.pop((t, C, xs.device.index or 0), None)
            moe_mod._PENDING.pop((t, C, xs.device.index or 0), None)
        select_all("serving")
        many = [moe_feed_forward_many(xs, list(sizes), **kw)]
        pre = [moe_mod.cublas_ksplit(t, C, xs.device, wait=False) for t in sizes]
        kss = [moe_mod.cublas_ksplit(t, C, xs.device) for t in sizes]
        many += [moe_feed_forward_many(xs, list(sizes), **kw) for _ in range(2)]
        many_skip = moe_feed_forward_many(xs, list(sizes), skip=skip, **kw)
        ops.select({"praxis.moe_route": "reference"})
        ref_many = moe_feed_forward_many(xs, list(sizes), **kw)
        select_all(None)
        check(all(torch.equal(a, b) for m in many for a, b in zip(m, ref_many))
              and all(torch.equal(a, s + b) for a, s, b in zip(many_skip, skip.split(list(sizes)), ref_many)),
              f"a. moe_feed_forward_many serving ops == with the reference route bitwise, T={sizes} (splits {kss}, "
              f"{'one router call' if len(set(kss)) == 1 and None not in kss else 'router per set'}; first call "
              f"with the probe {pre}), 3 calls; skip= == + the block's add")
    _check_route_served(device, router, bias, C, K)
    del fc1, fc2
    case_modulate(device, g)


def _check_route_served(device, router, bias, C: int, K: int) -> None:
    """Idea 206: the fused router at today's served calls, at the logit level on every row and all 128
    columns, seeds 1234 and 4321. The calls are the stage-0 table of experiments/czeo/route_check206/
    capture.py (job 2448: first, two later and a video call of a session, on policy_bench's prompt, G 196,
    and 'put the marker in the cup', G 192; the unguided pass G 187). A call routes rows of whole sets of Tw
    tokens (a whole set, a live window [global | last noised chunk | clean], a filled row cache's span, the
    last block's live rows) with the whole set's split, its sets' rows in one call when their splits
    agree (else one call per set). The reference's bits are F.linear(whole set fp32)[rows]; also ids /
    weights / the experts' scaled weights, and the served _route_rows / _route_many, == route_sigmoid_topk
    of the whole set at those rows."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import moe as moe_mod
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import cublas_ksplit, route_fused_raw, route_sigmoid_topk

    def whole(tw):
        return (tw, ((0, tw),))

    def window(tw, g, dead):   # a live window: [0, g) and [g + dead, tw) of the whole window
        return (tw, ((0, g), (g + dead, tw)))

    def span(tw, s, e):
        return (tw, ((s, e),))

    cases = []
    for gg in (196, 192):   # the two prompts' guided pass (G = 4 registers + anchor + text)
        n1, n2 = gg + 1092, gg + 3276   # first-call window (1 chunk), later window (2 chunks + clean)
        cases += [
            (f"first encoder whole T={n1}", (whole(n1),)),
            (f"first encoder row cache T={n1} rows [{gg}, {n1})", (span(n1, gg, n1),)),
            (f"later encoder pair whole T=({n2}, 3463)", (whole(n2), whole(3463))),
            (f"later encoder row cache T={n2} rows [{gg}, {gg + 2184})", (span(n2, gg, gg + 2184),)),
            (f"later encoder live window pair T=({n2}, 3463)", (window(n2, gg, 1092), window(3463, 187, 1092))),
            (f"later encoder live window T={n2} + last block live rows of 3463",
             (window(n2, gg, 1092), span(3463, 1279, 2371))),
            (f"later encoder live row cache T={n2} rows [{gg + 1092}, {gg + 2184})", (span(n2, gg + 1092, gg + 2184),)),
            (f"later encoder live row cache pair T=({n2}, 3463)",
             (span(n2, gg + 1092, gg + 2184), span(3463, 1279, 2371))),
        ]
    cases += [("first encoder unguided whole T=1279", (whole(1279),)),
              ("first decoder pair whole T=(4372, 4372)", (whole(4372), whole(4372))),
              ("later decoder live window pair T=(8740, 8740)", (window(8740, 4, 4368), window(8740, 4, 4368)))]
    t0 = time.monotonic()
    select_all("serving")
    rows_total = 0
    for name, segs in cases:
        sizes_tw = [tw for tw, _ in segs]
        kss = [cublas_ksplit(tw, C, device) for tw in sizes_tw]
        is_whole = all(sp == ((0, tw),) for tw, sp in segs)
        for seed in (1234, 4321):
            gs = torch.Generator(device=device).manual_seed(seed)
            wholes = [torch.randn(tw, C, generator=gs, device=device).to(torch.bfloat16) for tw in sizes_tw]
            idxs = [torch.cat([torch.arange(s, e, device=device) for s, e in sp]) for _, sp in segs]
            parts = [xw[i] for xw, i in zip(wholes, idxs)]
            x = torch.cat(parts)
            ref = torch.cat([F.linear(xw.float(), router.float())[i] for xw, i in zip(wholes, idxs)])
            refs = [route_sigmoid_topk(xw, router, bias, K) for xw in wholes]
            rids = torch.cat([r[0][i] for r, i in zip(refs, idxs)])
            rw = torch.cat([r[1][i] for r, i in zip(refs, idxs)])
            kw = dict(scale=2.5, want_ref=True, want_scaled=True, want_logits=True)
            if all(isinstance(ks, int) for ks in kss) and len(set(kss)) == 1:
                outs = [route_fused_raw(x, router, bias, ksplit=kss[0], **kw)]
            else:
                outs = [route_fused_raw(p, router, bias, ksplit=ks, **kw) for p, ks in zip(parts, kss)]
            logits = torch.cat([o[4] for o in outs])
            fids, fw, fscaled = (torch.cat([o[j] for o in outs]) for j in (1, 2, 3))
            sets = list(x.split([p.shape[0] for p in parts]))
            if is_whole:
                sids, sscaled = moe_mod._route_many(x, sets, router, bias, K, 2.5)
            elif all(isinstance(ks, int) for ks in kss):
                sids, sscaled = moe_mod._route_rows(x, sets, sizes_tw, router, bias, 2.5, K)
            else:
                sids = sscaled = None
            neq = logits != ref
            rows_total += ref.shape[0]
            check((is_whole or all(isinstance(ks, int) for ks in kss)) and torch.equal(logits, ref)
                  and torch.equal(fids, rids) and torch.equal(fw, rw) and torch.equal(fscaled, rw.float() * 2.5)
                  and sids is not None and torch.equal(sids, rids.to(torch.int32))
                  and torch.equal(sscaled, rw.float() * 2.5),
                  f"a. moe_route fused at the served call {name}, seed {seed}: logits == F.linear(whole set fp32)"
                  f"[rows] on all {ref.shape[0]} rows x {ref.shape[1]} columns (splits {kss}; bad rows "
                  f"{int(neq.any(1).sum())}, bad columns {int(neq.any(0).sum())}, max_abs "
                  f"{float((logits - ref).abs().max()):.3g}); ids / weights / scaled and the served "
                  f"{'_route_many' if is_whole else '_route_rows'} == reference")
    select_all(None)
    torch.cuda.synchronize(device)
    INFO.append(f"a. moe_route served calls (idea 206): {len(cases)} calls x 2 seeds, {rows_total} rows, "
                f"{time.monotonic() - t0:.1f} s")
    print(f"INFO {INFO[-1]}", flush=True)


def case_modulate(device, g) -> None:
    """praxis.modulate_rows / praxis.decoder_block_modulation "triton" vs their references, bitwise, at
    the served shapes: C 3072, 8 x 26 encoder grid, 6 latent frames per chunk, decoder grid 16 x 52
    (patch 2 x 2), 4 registers; windows of K = 1 (first call), 2 and 4 chunks."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.modulate import (decoder_block_modulation_ref, decoder_block_modulation_triton,
                                             modulate_rows_ref, modulate_rows_triton)
    C, h, w, fpc, n_reg = 3072, 8, 26, 6, 4
    bf = lambda *s, std=1.0: (torch.randn(*s, generator=g) * std).to(device, torch.bfloat16)   # noqa: E731
    weight, bias = bf(2 * C, C, std=C ** -0.5), bf(2 * C, std=0.1)
    for K in (1, 2, 4):
        t_rows = bf(1, K, 2 * C, std=0.3)
        shift, scale = t_rows.chunk(2, dim=-1)
        for what, tpr in (("encoder", fpc * h * w), ("decoder input", fpc * h * w * 4)):
            for k in ((K, K - 1) if what == "encoder" and K > 1 else (K,)):
                x = bf(1, k * tpr, C)
                out = modulate_rows_triton(x, shift[:, :k], scale[:, :k], tpr)
                again = modulate_rows_triton(x, shift[:, :k], scale[:, :k], tpr)
                ref = modulate_rows_ref(x, shift[:, :k], scale[:, :k], tpr)
                check(torch.equal(out, ref) and torch.equal(out, again),
                      f"a. modulate_rows triton == reference, {what} {k} chunk(s) T={k * tpr} "
                      f"({ops.compare(out, ref)}); repeat bitwise equal")
        cond = bf(1, K * fpc, h, w, C)
        x = bf(1, n_reg + K * fpc * h * w * 4, C)
        out = decoder_block_modulation_triton(x, cond, weight, bias, n_reg, (2, 2))
        again = decoder_block_modulation_triton(x, cond, weight, bias, n_reg, (2, 2))
        ref = decoder_block_modulation_ref(x, cond, weight, bias, n_reg, (2, 2))
        check(torch.equal(out, ref) and torch.equal(out, again),
              f"a. decoder_block_modulation triton == reference, Ndec={x.shape[1]} ({ops.compare(out, ref)}); "
              "repeat bitwise equal")
    case_mod_rows(device, g)
    case_dense_swiglu(device, g)
    if device.type == "cuda":
        case_dense_linear(device)   # leaves PRAXIS_LT_PINNED on, pins at the served shapes, for the cases below
        case_expert_gemm(device)
        case_rows_gemm(device)
        case_decoder_rows(device)
        case_pair_streams(device)
        case_fast_launch(device, g)


def case_dense_linear(device) -> None:
    """praxis.dense_linear / praxis.dense_matmul "lt_pinned" (PRAXIS_LT_PINNED): cuBLASLt algorithms pinned by
    dense_linear.tune at the served dense-GEMM shapes (C 3072, k / v 1024, dense hidden 11520, shared expert
    1280; rows: encoder windows 1279 / 1288 / 3463 / 3472, spans 1092 / 2184, decoder 4372 / 8740 / 8744),
    then at every shape the op == F.linear / x @ w (the reference) bitwise on two input sets, 3 repeats each,
    inputs unchanged; misaligned / non-contiguous inputs and setting off run the reference. Leaves the
    setting on with these pins, so the pair-streams / decoder-rows / row-cache cases after it run the pins."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import dense_linear as dl
    select_all("serving")
    czs.apply({"PRAXIS_LT_PINNED": True})
    gen = torch.Generator(device=device).manual_seed(115)
    C, KV, DH, H = 3072, 1024, 11520, 1280
    proj = {"q": (C, C, 0, False), "kv": (KV, C, 0, False), "out": (C, C, 0, True), "ffn_ab": (DH, C, 0, False),
            "ffn_down": (C, DH, 0, False), "sh_gu": (2 * H, C, 1, False), "sh_down": (C, H, 1, False)}
    rows = (1092, 1279, 1288, 2184, 3463, 3472, 4372, 8740, 8744)
    weights = {}
    for name, (N, K, lay, bias) in proj.items():
        w = torch.randn(*((N, K) if lay == 0 else (K, N)), device=device, generator=gen).to(torch.bfloat16) * 0.02
        weights[name] = (w, (torch.randn(N, device=device, generator=gen) * 0.1).to(torch.bfloat16) if bias else None)
    rec = {(proj[n][2], M, proj[n][0], proj[n][1], proj[n][3]): weights[n] for n in proj for M in rows}
    t0 = time.monotonic()
    dl.tune(rec, log=None)
    n_pin = sum(1 for k in rec if dl._PINS.get(k))
    print(f"   dense_linear: tuned {len(rec)} shapes, pinned {n_pin}, {time.monotonic() - t0:.1f} s", flush=True)
    bad = []
    for (lay, M, N, K, bias), (w, b) in rec.items():
        for _ in range(2):
            x = torch.randn(1, M, K, device=device, generator=gen).to(torch.bfloat16)
            snap = x.clone()
            if lay == 0:
                outs = [ops.call("praxis.dense_linear", x, w, b) for _ in range(3)]
                ref = F.linear(x, w, b)
            else:
                outs = [ops.call("praxis.dense_matmul", x[0], w) for _ in range(3)]
                ref = x[0] @ w
            if not (all(torch.equal(o, ref) for o in outs) and torch.equal(x, snap)):
                bad.append((lay, M, N, K, bias))
    check(not bad and n_pin > 0,
          f"a. dense_linear / dense_matmul lt_pinned == reference bitwise at {len(rec)} served shapes ({n_pin} pinned), "
          f"2 input sets x 3 repeats, inputs unchanged{'; bad ' + str(bad) if bad else ''}")
    w, b = weights["out"]
    big = torch.randn(1, 2184, 2 * C, device=device, generator=gen).to(torch.bfloat16)
    flat = torch.randn(2184 * C + 8, device=device, generator=gen).to(torch.bfloat16)
    views = (big[..., :C], flat[8:].view(1, 2184, C))
    fb = all(torch.equal(ops.call("praxis.dense_linear", v, w, b), F.linear(v, w, b)) for v in views)
    czs.apply({"PRAXIS_LT_PINNED": False})
    x = torch.randn(1, 2184, C, device=device, generator=gen).to(torch.bfloat16)
    fb = fb and torch.equal(ops.call("praxis.dense_linear", x, w, b), F.linear(x, w, b))
    czs.apply({"PRAXIS_LT_PINNED": True})
    check(fb, "a. dense_linear lt_pinned: non-contiguous / misaligned x and PRAXIS_LT_PINNED off run the reference")
    # idea 230 (PRAXIS_LT_TEXT_SPAN): tune_span's prompt-length variants of the keys at a noted window
    sub = {k: v for k, v in rec.items() if k[1] == 1279 and k[2:4] in ((C, C), (2 * H, C), (KV, C))}
    with dl.recording_windows() as wins:
        dl.note_text_window(1279)
    reps = dl.tune_span(sub, wins, span=4, log=None)
    want = {(k[0], k[1] + d, k[2], k[3], k[4]) for k in sub for d in (1, 2, 3)}
    known = all(k in dl._PINS for k in want) and set(reps) <= want
    bad = []
    for (lay, M, N, K, bias) in sorted(want):
        w, b = rec[(lay, 1279, N, K, bias)]
        for _ in range(2):
            x = torch.randn(1, M, K, device=device, generator=gen).to(torch.bfloat16)
            if lay == 0:
                ok = all(torch.equal(ops.call("praxis.dense_linear", x, w, b), F.linear(x, w, b)) for _ in range(2))
            else:
                ok = all(torch.equal(ops.call("praxis.dense_matmul", x[0], w), x[0] @ w) for _ in range(2))
            if not ok:
                bad.append((lay, M, N, K, bias))
    n_span = sum(1 for k in want if dl._PINS.get(k))
    check(known and not bad and wins == {1279},
          f"a. dense_linear tune_span (idea 230): {len(want)} prompt-length variants of window 1279 tuned (none "
          f"unknown, {n_span} pinned) == reference bitwise, 2 input sets x 2 repeats{'; bad ' + str(bad) if bad else ''}")


def case_expert_gemm(device) -> None:
    """Idea 210, the action expert: (1) praxis.expert_adaln_scales "lt_concat" (PRAXIS_EXPERT_ADALN_BATCHED, pins
    proven by dense_linear.tune_concat at Q 15 / 30) == the reference == each block's own F.linear on its own
    weight, every block's 1024 columns bitwise, 2 input sets x 3 repeats, inputs unchanged; setting off -> None.
    (2) adaln_norm / adaln_residual_norm "triton" reading a strided scale slice in place == the contiguous scale
    (main) == the reference, bitwise, incl. +-0 / subnormal / inf. (3) tap_norm_frames with
    PRAXIS_EXPERT_NORM_TUNING (2 warps, one row per program) == main's launch == the reference at the served
    shapes (first 1092 rows; later 3276 with and without the 1092 dead rows), incl. special values.
    (4) tap_proj through praxis.dense_linear out= (lt_pinned) == torch.mm(feat, W.t(), out=) at 1092 / 3276 rows."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import dense_linear as dl
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import norms
    select_all("serving")
    czs.apply({"PRAXIS_LT_PINNED": True, "PRAXIS_EXPERT_ADALN_BATCHED": True})
    gen = torch.Generator(device=device).manual_seed(210)
    D, NB = 1024, 32
    ws_ = [(torch.randn(D, D, device=device, generator=gen) * 0.02).to(torch.bfloat16) for _ in range(NB)]
    bs_ = [(torch.randn(D, device=device, generator=gen) * 0.1).to(torch.bfloat16) for _ in range(NB)]
    Wc, bc = torch.cat(ws_).contiguous(), torch.cat(bs_).contiguous()
    with dl.recording():
        for Q in (15, 30):
            dl.adaln_concat(F.silu(torch.randn(1, Q, D, device=device, generator=gen).to(torch.bfloat16)), Wc, bc, D)
    t0 = time.monotonic()
    rep = dl.tune_concat(log=None)
    n_pin = sum(1 for k in rep if dl._CAT_PINS.get(k))
    print(f"   expert AdaLN concat: tuned {len(rep)} shapes, pinned {n_pin}, {time.monotonic() - t0:.1f} s: "
          f"{ {k[0]: (r.get('exact'), r.get('main_ms'), r.get('best_ms')) for k, r in rep.items()} }", flush=True)
    bad = []
    for Q in (15, 30):
        for _ in range(2):
            x = F.silu(torch.randn(1, Q, D, device=device, generator=gen).to(torch.bfloat16))
            snap = x.clone()
            outs = [ops.call("praxis.expert_adaln_scales", x, Wc, bc, D) for _ in range(3)]
            ref = dl.expert_adaln_scales_ref(x, Wc, bc, D)
            own = [F.linear(x, w, b) for w, b in zip(ws_, bs_)]
            ok = all(torch.equal(o, ref) for o in outs) and torch.equal(x, snap) and all(
                torch.equal(outs[0][..., i * D:(i + 1) * D], own[i]) for i in range(NB))
            ok = ok and dl.adaln_concat(x, Wc, bc, D) is not None
            if not ok:
                bad.append(Q)
    czs.apply({"PRAXIS_EXPERT_ADALN_BATCHED": False})
    off_none = dl.adaln_concat(x, Wc, bc, D) is None
    czs.apply({"PRAXIS_EXPERT_ADALN_BATCHED": True})
    check(not bad and n_pin == 2 and off_none,
          f"a. expert_adaln_scales lt_concat == reference == per-block F.linear bitwise at Q 15 / 30 ({n_pin} pinned), "
          f"2 input sets x 3 repeats, inputs unchanged; setting off -> per-block{'; bad ' + str(bad) if bad else ''}")
    # (2) the norms on a strided scale slice
    bad = []
    for Q in (15, 30):
        for kind in ("plain", "special"):
            xa = (torch.randn(1, Q, D, device=device, generator=gen) * 2).to(torch.bfloat16)
            da = (torch.randn(1, Q, D, device=device, generator=gen)).to(torch.bfloat16)
            wide = (torch.randn(1, Q, NB * D, device=device, generator=gen) * 0.3).to(torch.bfloat16)
            if kind == "special":
                sp = torch.tensor([0.0, -0.0, 1e-40, -1e-40, float("inf"), 3e38], device=device).to(torch.bfloat16)
                wide.view(-1)[::97] = sp.repeat(wide.numel() // 97 // 6 + 1)[: wide.view(-1)[::97].numel()]
                xa.view(-1)[::131] = sp.repeat(xa.numel() // 131 // 6 + 1)[: xa.view(-1)[::131].numel()]
            for i in (0, 5, NB - 1):
                sl = wide[..., i * D:(i + 1) * D]
                sc = sl.contiguous()
                h1, h2 = norms.adaln_norm_triton(xa, sl), norms.adaln_norm_triton(xa, sc)
                r1 = norms.adaln_residual_norm_triton(xa, da, sl)
                r2 = norms.adaln_residual_norm_triton(xa, da, sc)
                hr, rr = norms.adaln_norm_ref(xa, sc), norms.adaln_residual_norm_ref(xa, da, sc)
                eq = lambda a, b: torch.equal(a.view(torch.int16), b.view(torch.int16))   # noqa: E731
                if not (eq(h1, h2) and eq(h1, hr) and eq(r1[0], r2[0]) and eq(r1[1], r2[1]) and eq(r1[1], rr[1])
                        and eq(r1[0], rr[0])):
                    bad.append((Q, kind, i))
    check(not bad, f"a. adaln_norm / adaln_residual_norm triton on a strided scale slice == contiguous scale (main) == "
                   f"reference bitwise, Q 15 / 30, plain and +-0 / subnormal / inf{'; bad ' + str(bad) if bad else ''}")
    # (3) tap_norm_frames tuned launch
    bad = []
    C = 3072
    tw = (torch.randn(C, device=device, generator=gen) * 0.5).to(torch.bfloat16)
    for G, nn_, nc, nd in ((196, 1092, 0, 0), (196, 2184, 1092, 1092), (187, 2184, 1092, 1092), (196, 2184, 1092, 0)):
        S = G + nn_ - nd + nc
        for kind in ("plain", "special"):
            tap = (torch.randn(1, S, C, device=device, generator=gen) * 2).to(torch.bfloat16)
            if kind == "special":
                sp = torch.tensor([0.0, -0.0, 1e-40, -1e-40, float("inf"), 3e38], device=device).to(torch.bfloat16)
                tap.view(-1)[::89] = sp.repeat(tap.numel() // 89 // 6 + 1)[: tap.view(-1)[::89].numel()]
                tap[0, G + 2] = 0
            czs.apply({"PRAXIS_EXPERT_NORM_TUNING": False})
            main = norms.tap_norm_frames_triton(tap, tw, G, nn_, nc, nd)
            czs.apply({"PRAXIS_EXPERT_NORM_TUNING": True})
            tuned = [norms.tap_norm_frames_triton(tap, tw, G, nn_, nc, nd) for _ in range(2)]
            ref = norms.tap_norm_frames_ref(tap, tw, G, nn_, nc, nd)
            eq = lambda a, b: torch.equal(a.view(torch.int16), b.view(torch.int16))   # noqa: E731
            if not (all(eq(t, main) for t in tuned) and (kind == "special" or eq(main, ref))):
                bad.append((G, nn_, nc, nd, kind))
    check(not bad, f"a. tap_norm_frames PRAXIS_EXPERT_NORM_TUNING == main's launch bitwise (and == reference on plain "
                   f"inputs) at first / later / later-dead shapes, plain and special values{'; bad ' + str(bad) if bad else ''}")
    # (4) tap_proj into the kv buffer rows through dense_linear out=
    bad = []
    Wt = (torch.randn(D, C, device=device, generator=gen) * 0.02).to(torch.bfloat16)
    rec = {(dl.TN, M, D, C, False): (Wt, None) for M in (1092, 3276)}
    dl.tune(rec, log=None)
    for M in (1092, 3276):
        feat = torch.randn(M, C, device=device, generator=gen).to(torch.bfloat16)
        buf = torch.empty(196 + M, D, device=device, dtype=torch.bfloat16)
        buf2 = torch.empty_like(buf)
        ops.call("praxis.dense_linear", feat, Wt, None, buf[196:])
        torch.mm(feat, Wt.t(), out=buf2[196:])
        if not torch.equal(buf[196:], buf2[196:]):
            bad.append(M)
    check(not bad, f"a. tap_proj via dense_linear out= (lt_pinned, pins "
                   f"{[bool(dl._PINS.get(k)) for k in rec]}) == torch.mm out= bitwise at 1092 / 3276 rows"
                   f"{'; bad ' + str(bad) if bad else ''}")


def case_rows_gemm(device) -> None:
    """dense_linear.rows_linear (PRAXIS_ROWS_GEMM_PINNED, idea 176): the row cache's step-2 k / v / gate and the
    live window's step-1 gate at the rows' own count with pins proven by tune_rows, at the served shapes
    (R of M_whole at offset: 1092 of 3472 / 3463 / 1288 / 1279 at 196 / 187, 2380 / 2371 of 3472 / 3463 at 0)
    == main's padded GEMM narrowed to the rows bitwise, 2 input sets x 3 repeats, inputs unchanged; F.linear
    at R rows differs at some shape (the pins are needed); an untuned shape, a misaligned input and the
    setting off return None (main's path). Restores the setting."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import dense_linear as dl
    prev = czs.PRAXIS_ROWS_GEMM_PINNED
    czs.apply({"PRAXIS_LT_PINNED": True, "PRAXIS_ROWS_GEMM_PINNED": True})
    gen = torch.Generator(device=device).manual_seed(176)
    C = 3072
    ws = {n: (torch.randn(n, C, device=device, generator=gen) * 0.02).to(torch.bfloat16) for n in (1024, 24)}
    shapes = [(ref, R, n, Mw, off) for (R, Mw, off) in ((1092, 3472, 196), (1092, 3463, 187), (1092, 1288, 196),
                                                         (1092, 1279, 187))
              for ref, n in (("dense", 1024), ("linear", 24))]
    shapes += [("linear", R, 24, Mw, 0) for R, Mw in ((2380, 3472), (2371, 3463))]

    def padded(ref, x, w, Mw, off):
        buf = x.new_zeros(1, Mw, C)
        buf[:, off:off + x.shape[1]].copy_(x)
        full = ops.call("praxis.dense_linear", buf, w) if ref == "dense" else F.linear(buf, w)
        return full.narrow(1, off, x.shape[1])

    with dl.recording_rows() as rec:
        for ref, R, n, Mw, off in shapes:
            assert dl.rows_linear(torch.zeros(1, R, C, device=device, dtype=torch.bfloat16), ws[n], Mw, off,
                                  ref) is None
    t0 = time.monotonic()
    dl.tune_rows(rec, span=2, log=None)
    keys = [(ref, R, n, C, Mw, off) for ref, R, n, Mw, off in shapes]
    n_pin = sum(1 for k in keys if dl._ROW_PINS.get(k))
    print(f"   rows GEMM: tuned {len(dl._ROW_PINS)} shapes, pinned {n_pin} of the {len(keys)} served, "
          f"{time.monotonic() - t0:.1f} s", flush=True)
    snap_pins = {k: (v[0].clone(), v[1]) if v else v for k, v in dl._ROW_PINS.items()}
    bad, plain_differs = [], []
    for ref, R, n, Mw, off in shapes:
        for _ in range(2):
            x = torch.randn(1, R, C, device=device, generator=gen).to(torch.bfloat16)
            snap = x.clone()
            want = padded(ref, x, ws[n], Mw, off)
            outs = [dl.rows_linear(x, ws[n], Mw, off, ref) for _ in range(3)]
            if dl._ROW_PINS.get((ref, R, n, C, Mw, off)):
                if not (all(o is not None and torch.equal(o, want) for o in outs) and torch.equal(x, snap)):
                    bad.append((ref, R, n, Mw, off))
            elif any(o is not None for o in outs):
                bad.append((ref, R, n, Mw, off, "unpinned served"))
            if not torch.equal(F.linear(x, ws[n]), want):
                plain_differs.append((ref, R, n, Mw, off))
    same_pins = set(snap_pins) == set(dl._ROW_PINS) and all(
        (bool(a) == bool(dl._ROW_PINS[k])) and (not a or torch.equal(a[0], dl._ROW_PINS[k][0]))
        for k, a in snap_pins.items())
    check(not bad and n_pin > 0 and same_pins,
          f"a. rows_linear pinned == main's padded GEMM narrowed bitwise at {len(keys)} served shapes ({n_pin} "
          f"pinned), 2 input sets x 3 repeats, inputs unchanged, pin table unchanged"
          f"{'; bad ' + str(bad) if bad else ''}")
    check(bool(plain_differs), f"a. rows_linear negative control: F.linear at the rows' count differs from the "
          f"padded GEMM at {len(plain_differs)} of {2 * len(shapes)} (shape, input) cases")
    x = torch.randn(1, 1092, C, device=device, generator=gen).to(torch.bfloat16)
    flat = torch.randn(1092 * C + 8, device=device, generator=gen).to(torch.bfloat16)
    fb = dl.rows_linear(x, ws[1024], 3472 + 40, 196 + 40, "dense") is None   # untuned (another prompt length)
    fb = fb and dl.rows_linear(flat[8:].view(1, 1092, C), ws[1024], 3472, 196, "dense") is None
    czs.apply({"PRAXIS_ROWS_GEMM_PINNED": False})
    fb = fb and dl.rows_linear(x, ws[1024], 3472, 196, "dense") is None
    czs.apply({"PRAXIS_ROWS_GEMM_PINNED": prev})
    check(fb and len(dl._ROW_PINS) == len(snap_pins),
          "a. rows_linear: an untuned shape, a misaligned x and PRAXIS_ROWS_GEMM_PINNED off return None (main's "
          "padded path), no tuning at call time")


def case_pair_streams(device) -> None:
    """PRAXIS_PAIR_STREAMS at the served widths (C 3072, 24 / 8 heads of 128, dense hidden 11520, 128
    experts top 8 of hidden 1280), serving ops: an encoder block (dense, and MoE) over the guided +
    unguided pair (TransformerBlock.forward_many, G196 / G187 windows; first call 1288 / 1279, later
    3472 / 3463) with pair_streams 1 (pass 1's attention half on the side stream) and 2 (also the dense
    feed-forward) == pair_streams 0 (main's composition), bitwise; with and without the caller's ln_in
    (hs) and the deferred residual (dense); 2 repeats; inputs unchanged."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import MoEFeedForward, SwiGLUFeedForward, TransformerBlock
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.rope import RotaryTable
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import WindowLayout
    select_all("serving")
    gen = torch.Generator(device=device).manual_seed(41)
    C = 3072

    def init(mod):
        for _, p in mod.named_parameters():
            p.data.normal_(0.0, 0.05 if p.dim() == 1 else p.shape[-1] ** -0.5, generator=gen)
        for name, b in mod.named_buffers():
            if name.endswith("expert_bias"):
                b.normal_(0.0, 0.01, generator=gen)
        return mod

    rt = RotaryTable(dim=128, effective_dim=64, base=10000, table_size=4096)
    enc = lambda g_, fr, cl: WindowLayout(num_global=g_, frames=fr, tokens_per_frame=182, chunk_frames=6,  # noqa: E731
                                          num_clean_frames=cl)
    for kind in ("dense", "moe"):
        with torch.device(device):
            ffn = (SwiGLUFeedForward(C, 11520) if kind == "dense"
                   else MoEFeedForward(dim=C, hidden=1280, num_experts=128, top_k=8, routed_scaling_factor=2.5))
            block = TransformerBlock(ffn=ffn, dim=C, head_dim=128, num_kv_heads=8, layer_index=1 if kind == "dense" else 3,
                                     flex_backend="flex").to(torch.bfloat16)
        if kind == "moe":
            block.ffn.expert_bias = block.ffn.expert_bias.float()
        init(block)
        for call, lays in (("first", (enc(196, 6, 0), enc(187, 6, 0))), ("later", (enc(196, 12, 6), enc(187, 12, 6)))):
            xs = [torch.randn(1, lay.num_tokens, C, generator=gen, device=device).to(torch.bfloat16) for lay in lays]
            ropes = [rt.cached(torch.randint(0, 4096, (1, lay.num_tokens), generator=gen, device=device))
                     for lay in lays]
            hs = [torch.randn(1, lay.num_tokens, C, generator=gen, device=device).to(torch.bfloat16) for lay in lays]
            snap = [t.clone() for t in xs + hs]
            variants = [("no hs", {})]
            if kind == "dense":
                variants += [("hs, defer", {"hs": hs, "defer": True})]
            for vname, kw in variants:
                def run(mode, kw=kw):
                    out = block.forward_many(xs, ropes=ropes, layouts=list(lays), pair_streams=mode, **kw)
                    return [t for part in out for t in part] if kw.get("defer") else list(out)
                main = run(0)
                got = {mode: [run(mode) for _ in range(2)] for mode in (1, 2)}
                torch.cuda.synchronize(device)
                eq = {mode: all(torch.equal(a, b) for outs in rs for a, b in zip(outs, main)) for mode, rs in got.items()}
                unchanged = all(torch.equal(a, b) for a, b in zip(snap, xs + hs))
                check(all(eq.values()) and unchanged,
                      f"a. encoder {kind} block pair, PRAXIS_PAIR_STREAMS 1 / 2 == 0 (bitwise, 2 repeats), {call} "
                      f"N={[lay.num_tokens for lay in lays]} {vname}: {eq}, inputs unchanged {unchanged}")
                del main, got
        del block, ffn
        torch.cuda.empty_cache()
    select_all(None)


def case_fast_launch(device, g) -> None:
    """kernels/launch.py's FastKernel (the JIT's CompiledKernel cached per specialization, launched
    directly): bitwise the JIT launcher's output at served shapes, the JIT's own lookup returns the cached
    kernel on every cached launch (set_verify), and calls outside the modelled specialization (unaligned
    pointer, int outside int32) take the JIT launcher. main() enables set_verify for the whole run."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import launch
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import modulate as M
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import rms_norm as R
    C = 3072
    w = (torch.randn(C, generator=g) * 0.2).to(device, torch.bfloat16)
    s = torch.tensor(0.5).to(device, torch.bfloat16)
    for n in (1279, 1280, 3463, 8740):
        x = torch.randn(n, C, generator=g).to(device, torch.bfloat16)
        launch.set_enabled(False)
        ref = R.block_rms_norm(x, w, s, 1e-6)
        launch.set_enabled(True)
        f0 = R._BLOCK_RMS_NORM.n_fast
        outs = [R.block_rms_norm(x, w, s, 1e-6) for _ in range(3)]
        check(all(torch.equal(o, ref) for o in outs) and R._BLOCK_RMS_NORM.n_fast - f0 == 3,
              f"a. block_rms_norm FastKernel launch == JIT launch bitwise, N={n}, 3 cached launches verified")
    buf = torch.randn(1280 * C + 8, generator=g).to(device, torch.bfloat16)
    xmis = buf[1:1 + 1280 * C].view(1280, C)
    f0, j0 = R._BLOCK_RMS_NORM.n_fast, R._BLOCK_RMS_NORM.n_jit
    got = R.block_rms_norm(xmis, w, s, 1e-6)
    check(R._BLOCK_RMS_NORM.n_fast == f0 and R._BLOCK_RMS_NORM.n_jit == j0 + 1
          and torch.equal(got, R.block_rms_norm(xmis.clone(), w, s, 1e-6)),
          "a. FastKernel: a 2-byte-aligned input takes the JIT launcher, output == aligned copy's")
    xm = torch.randn(1, 364, C, generator=g).to(device, torch.bfloat16)
    sh, sc = [(torch.randn(1, 1, C, generator=g) * 0.1).to(device, torch.bfloat16) for _ in range(2)]
    launch.set_enabled(False)
    ref = M.modulate_chunk_rows(xm, sh, sc, 364)
    launch.set_enabled(True)
    f0 = M._MODULATE_ROWS.n_fast
    got = M.modulate_chunk_rows(xm, sh, sc, 2 ** 31 + 5)
    check(M._MODULATE_ROWS.n_fast == f0 and torch.equal(got, ref),
          "a. FastKernel: an int outside int32 takes the JIT launcher (same rows as tokens_per_row=T)")


def case_decoder_rows(device) -> None:
    """PRAXIS_DECODER_ROW_BATCH at the served widths (C 3072, 24 / 8 heads of 128, dense hidden 11520,
    128 experts top 8 of hidden 1280): a decoder block (dense, and MoE) over the guided + unguided pass
    as one [2, N, C] batch (TransformerBlock.forward_batched) == main's lockstep pair (forward_many) ==
    each pass's forward, bitwise, at the served decoder N (4372 first, 8740 later); 2 repeats."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import MoEFeedForward, SwiGLUFeedForward, TransformerBlock
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.rope import RotaryTable
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.window_layout import WindowLayout, decoder_positions
    gen = torch.Generator(device=device).manual_seed(37)
    C = 3072

    def init(mod):
        for _, p in mod.named_parameters():
            p.data.normal_(0.0, 0.05 if p.dim() == 1 else p.shape[-1] ** -0.5, generator=gen)
        for name, b in mod.named_buffers():
            if name.endswith("expert_bias"):
                b.normal_(0.0, 0.01, generator=gen)
        return mod

    rt = RotaryTable(dim=128, effective_dim=64, base=10000, table_size=4096)
    for kind in ("dense", "moe"):
        with torch.device(device):
            ffn = (SwiGLUFeedForward(C, 11520) if kind == "dense"
                   else MoEFeedForward(dim=C, hidden=1280, num_experts=128, top_k=8, routed_scaling_factor=2.5))
            block = TransformerBlock(ffn=ffn, dim=C, head_dim=128, num_kv_heads=8, layer_index=1 if kind == "dense" else 3,
                                     flex_backend="flex").to(torch.bfloat16)
        if kind == "moe":
            block.ffn.expert_bias = block.ffn.expert_bias.float()
        init(block)
        for frames in (6, 12):
            layout = WindowLayout(num_global=4, frames=frames, tokens_per_frame=728, chunk_frames=6)
            n = layout.num_tokens
            ids = decoder_positions(num_registers=4, frames=frames, height=14, width=52, device=device)
            rope = rt.cached(ids)[:, :n]
            xb = torch.randn(2, n, C, generator=gen, device=device).to(torch.bfloat16)
            x0 = xb.clone()
            batched = [block.forward_batched(xb, rope=rope, layout=layout) for _ in range(2)]
            lock = block.forward_many([xb[0:1], xb[1:2]], ropes=[rope, rope], layouts=[layout, layout])
            own = [block(xb[i:i + 1], rope=rope, layout=layout) for i in range(2)]
            # idea 119: the batched path with the lockstep path's residual-stream fusions
            # (PRAXIS_DECODER_BATCHED_FUSIONS: attention residual + ln_out as add_block_rms_norm, the MoE
            # residual in the finalize, a dense block's deferred add) == the composition, 2 repeats
            fz = ("attn_add", "moe_skip")
            fused = [block.forward_batched(xb, rope=rope, layout=layout, fusions=fz) for _ in range(2)]
            h_in = ops.call("praxis.block_rms_norm", xb, block.ln_in.weight, block.s, block.ln_in.eps)
            given_h = block.forward_batched(xb, rope=rope, layout=layout, h=h_in, fusions=fz)
            parts = {"vs_lockstep": all(torch.equal(bt[i:i + 1], lock[i]) for bt in batched for i in range(2)),
                     "vs_own_forward": all(torch.equal(batched[0][i:i + 1], own[i]) for i in range(2)),
                     "lockstep_vs_own": all(torch.equal(lock[i], own[i]) for i in range(2)),
                     "repeat": torch.equal(batched[0], batched[1]), "input_unchanged": torch.equal(xb, x0),
                     "fused_vs_composition": all(torch.equal(f, batched[0]) for f in fused),
                     "fused_given_h": torch.equal(given_h, batched[0]),
                     "fused_vs_lockstep": all(torch.equal(fused[0][i:i + 1], lock[i]) for i in range(2))}
            if kind == "dense":
                xd, dd = block.forward_batched(xb, rope=rope, layout=layout, defer=True, fusions=fz)
                parts["defer_x_plus_delta"] = torch.equal(xd + dd, batched[0])
            ok = (parts["vs_lockstep"] and parts["repeat"] and parts["input_unchanged"] and batched[0].is_contiguous()
                  and parts["fused_vs_composition"] and parts["fused_given_h"] and parts["fused_vs_lockstep"]
                  and parts.get("defer_x_plus_delta", True) and torch.equal(xb, x0))
            if kind == "dense":
                ok = ok and parts["vs_own_forward"]
            check(ok, f"a. decoder {kind} block, guided + unguided pass as one [2, {n}, {C}] batch == main's lockstep "
                      f"pair{' == each pass forward' if kind == 'dense' else ''} (bitwise, 2 repeats) {parts} "
                      f"(vs reference-free: {ops.compare(batched[0][1:2], own[1])})")
        del block, ffn
        torch.cuda.empty_cache()


def case_mod_rows(device, g) -> None:
    """praxis.decoder_mod_rows "packed" (one GEMM over the 6 decoder modulators concatenated) bitwise
    equal to the per-block GEMMs at the served low-res rows (7 x 26 grid, 6 or 12 frames: M 1093 /
    2185), and decoder_block_modulation triton given those rows == without them == reference."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.modulate import (decoder_block_modulation_ref, decoder_block_modulation_triton,
                                             decoder_mod_rows_packed, decoder_mod_rows_ref)
    C, h, w, n_reg, depth = 3072, 7, 26, 4, 6
    bf = lambda *s, std=1.0: (torch.randn(*s, generator=g) * std).to(device, torch.bfloat16)   # noqa: E731
    ws = [bf(2 * C, C, std=C ** -0.5) for _ in range(depth)]
    bs = [bf(2 * C, std=0.1) for _ in range(depth)]
    packed = (torch.cat(ws).contiguous(), torch.cat(bs).contiguous())
    for frames in (6, 12):
        cond = bf(1, frames, h, w, C)
        ref = decoder_mod_rows_ref(cond, ws, bs)
        runs = [decoder_mod_rows_packed(cond, ws, bs, packed) for _ in range(3)]
        check(all(all(torch.equal(a, b) for a, b in zip(r, ref)) for r in runs),
              f"a. decoder_mod_rows packed == per-block GEMMs bitwise, M={1 + frames * h * w}, 3 repeats")
        cond2 = bf(1, frames, h, w, C)
        r2 = decoder_mod_rows_packed(cond2, ws, bs, packed)
        check(all(torch.equal(a, b) for a, b in zip(r2, decoder_mod_rows_ref(cond2, ws, bs)))
              and not torch.equal(r2[0], runs[0][0]), "a. decoder_mod_rows packed: a second input set")
        x = bf(1, n_reg + frames * h * w * 4, C)
        for i in (0, depth - 1):
            with_rows = decoder_block_modulation_triton(x, cond, ws[i], bs[i], n_reg, (2, 2), rows=runs[0][i])
            without = decoder_block_modulation_triton(x, cond, ws[i], bs[i], n_reg, (2, 2))
            full = decoder_block_modulation_ref(x, cond, ws[i], bs[i], n_reg, (2, 2))
            check(torch.equal(with_rows, without) and torch.equal(with_rows, full),
                  f"a. decoder_block_modulation triton with packed rows == without == reference, block {i}, "
                  f"Ndec={x.shape[1]}")
        # the batched decoder pair (PRAXIS_DECODER_ROW_BATCH): both conditionings' rows from one packed
        # GEMM at B=2, then one B=2 modulation launch, from one input broadcast (block 0: batch stride 0)
        # and from two inputs (later blocks): each sequence == its own B=1 calls == the B=2 reference
        cond_b = torch.cat([cond, cond2])
        rows_b = [decoder_mod_rows_packed(cond_b, ws, bs, packed) for _ in range(2)]
        rows_1 = [runs[0], r2]
        check(all(torch.equal(rb[i][j:j + 1], rows_1[j][i]) for rb in rows_b for i in range(depth) for j in range(2))
              and all(torch.equal(a, b) for a, b in zip(rows_b[0], decoder_mod_rows_ref(cond_b, ws, bs))),
              f"a. decoder_mod_rows packed at B=2 == per-cond B=1 == reference at B=2 bitwise, M=2x{1 + frames * h * w}, "
              "2 repeats")
        x2 = torch.cat([x, bf(1, n_reg + frames * h * w * 4, C)])
        for xin, what in ((x.expand(2, -1, -1), "broadcast input"), (x2, "two inputs")):
            for i in (0, depth - 1):
                outs_b = [decoder_block_modulation_triton(xin, cond_b, ws[i], bs[i], n_reg, (2, 2), rows=rows_b[0][i])
                          for _ in range(2)]
                no_rows = decoder_block_modulation_triton(xin, cond_b, ws[i], bs[i], n_reg, (2, 2))
                ref_b = decoder_block_modulation_ref(xin, cond_b, ws[i], bs[i], n_reg, (2, 2))
                per = [decoder_block_modulation_triton(xin[j:j + 1], cond_b[j:j + 1], ws[i], bs[i], n_reg, (2, 2),
                                                       rows=rows_1[j][i]) for j in range(2)]
                check(all(torch.equal(o, ref_b) for o in outs_b) and torch.equal(no_rows, ref_b)
                      and all(torch.equal(outs_b[0][j:j + 1], per[j]) for j in range(2)) and outs_b[0].is_contiguous(),
                      f"a. decoder_block_modulation triton at B=2 ({what}) == reference at B=2 == per-sequence B=1 "
                      f"bitwise, block {i}, Ndec={x.shape[1]}, 2 repeats")


def case_dense_swiglu(device, g) -> None:
    """praxis.dense_swiglu "fused" (cuBLAS GEMMs + one-pass silu*mul) bitwise equal to the reference
    at the served encoder / decoder N (width 3072, hidden 11520); its activation over every bf16 gate."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import dense_swiglu_ref
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.swiglu import dense_swiglu_fused, silu_mul2
    pats = torch.arange(-2 ** 15, 2 ** 15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    pats = pats[torch.isfinite(pats.float())].to(device)
    n = pats.numel() // 1024 * 1024
    gate = torch.cat([pats[:n], pats[-1024:]]).view(-1, 1024)
    up = torch.randn(gate.shape, generator=g).to(device, torch.bfloat16)
    check(torch.equal(silu_mul2(gate, up).view(torch.int16), (torch.nn.functional.silu(gate) * up).view(torch.int16)),
          f"a. silu_mul2 == eager silu(a) * b over all {pats.numel()} finite bf16 gates")
    C, H = 3072, 11520
    aw = (torch.randn(H, C, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    bw = (torch.randn(H, C, generator=g) * C ** -0.5).to(device, torch.bfloat16)
    for N in (1279, 1288, 3463, 3472, 4372, 8740):
        x = torch.randn(1, N, C, generator=g).to(device, torch.bfloat16)
        x0 = x.clone()
        outs = [dense_swiglu_fused(x, aw, bw) for _ in range(3)]
        ref = dense_swiglu_ref(x, aw, bw)
        check(all(torch.equal(o, ref) for o in outs) and torch.equal(x, x0),
              f"a. dense_swiglu fused == reference bitwise, N={N}, 3 repeats, input unchanged")
    # "gemm_fused": the one-kernel a|b GEMM + silu*mul (kernels/dense_gemm.py), the kernel itself at
    # every served N (also those the op routes to "fused") and the op through its M gate; x a row view
    # of a two-pass buffer as forward_many passes it
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.dense_gemm import swiglu_gemm_tma
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.swiglu import GEMM_FUSED_CONFIG, dense_swiglu_gemm_fused
    for N in (1279, 1288, 3463, 3472, 4372, 8740):
        buf = torch.randn(1, N + 1288, C, generator=g).to(device, torch.bfloat16)
        x = buf[:, 1288:]
        x0 = x.clone()
        ref = dense_swiglu_ref(x, aw, bw)
        kern = [swiglu_gemm_tma(x, aw, bw, GEMM_FUSED_CONFIG) for _ in range(2)]
        op = [dense_swiglu_gemm_fused(x, aw, bw) for _ in range(2)]
        check(all(torch.equal(o, ref) for o in kern + op) and torch.equal(x, x0),
              f"a. dense_swiglu gemm_fused (kernel and op) == reference bitwise, N={N} (row view), "
              f"2 repeats, input unchanged")
    # its epilogue over every finite bf16 gate, through the kernel: x[:, 0] = 1 makes the a GEMM's
    # output exactly a_weight[:, 0] (the gate patterns), x[:, 1] scales b_weight[:, 1]
    ok, n_g = gemm_epilogue_all_gates(device, g, pats)
    check(ok, f"a. dense_swiglu gemm_fused epilogue == reference over all {n_g} finite bf16 gates")


def gemm_epilogue_all_gates(device, g, pats):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import dense_swiglu_ref
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.dense_gemm import swiglu_gemm_tma
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.swiglu import GEMM_FUSED_CONFIG
    bn = GEMM_FUSED_CONFIG[1]
    n_pad = -(-pats.numel() // bn) * bn
    gates = torch.cat([pats, pats[:n_pad - pats.numel()]])
    K, M = 64, 128
    aw = torch.zeros(n_pad, K, device=device, dtype=torch.bfloat16)
    bw = torch.zeros(n_pad, K, device=device, dtype=torch.bfloat16)
    aw[:, 0] = gates
    bw[:, 1] = torch.randn(n_pad, generator=g).to(device, torch.bfloat16)
    x = torch.zeros(M, K, device=device, dtype=torch.bfloat16)
    x[:, 0] = 1.0
    x[:, 1] = torch.randn(M, generator=g).to(device, torch.bfloat16)
    out = swiglu_gemm_tma(x, aw, bw, GEMM_FUSED_CONFIG)
    ref = dense_swiglu_ref(x, aw, bw)
    return bool(torch.equal(out.view(torch.int16), ref.view(torch.int16))), int(pats.numel())


def tiny_dit(device):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import PraxisTransformer
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig
    arch = PraxisArchConfig(dim=128, timestep_dim=16, num_registers=2, head_dim=32, num_kv_heads=2,
                            dense_ffn_hidden=64, num_routed_experts=8, top_k=2, expert_hidden=32,
                            rope_effective_dim=16, text_dim=16, latent_channels=8, encoder_depth=3,
                            encoder_dense_blocks=(0,), tap_blocks=(0, 2), decoder_depth=2, decoder_dense_blocks=(0,),
                            decoder_channels=2, expert_dim=64, expert_layers=4, expert_heads=2, expert_head_dim=32,
                            expert_trunk_dim=128, expert_rope_dim=32, expert_rope_effective_dim=16, action_dim=4,
                            proprio_dim=3, num_future_per_chunk=2, max_chunks=4)
    torch.manual_seed(0)
    m = PraxisTransformer(arch)
    for p in m.parameters():
        nn.init.normal_(p, std=0.1)
    for name, b in m.named_buffers():
        if name.endswith(("freqs", "phases")):
            nn.init.normal_(b)
    return m.to(device, torch.bfloat16).eval()


def case_tiny_dit(device) -> None:
    m = tiny_dit(device)
    for K in (1, 2):
        g = torch.Generator(device="cpu").manual_seed(K)
        F, h, w = 3, 8, 8   # >= 128 tokens per window: the flex kernel runs, not its short-window fallback
        bf = lambda *s: torch.randn(*s, generator=g).to(device, torch.bfloat16)   # noqa: E731
        args = (bf(1, 8, K * F, h, w), bf(1, 7, 16), torch.rand(1, K, generator=g).to(device, torch.bfloat16))
        kw = dict(anchor=bf(1, 8, 1, h, w), clean=None if K == 1 else bf(1, 8, (K - 1) * F, h, w),
                  noised_actions=torch.randn(1, K * F, 4, generator=g).to(device),
                  action_timestep=torch.rand(1, K, generator=g).to(device),
                  proprio=torch.randn(1, K, 3, generator=g).to(device))
        select_all(None)
        ref = m(*args, **kw)
        select_all("serving")
        out = m(*args, **kw)
        for part, a, b in (("video", out[0], ref[0]), ("action", out[1], ref[1])):
            d = ops.compare(a, b)
            check(d.cosine > 0.999, f"b. tiny DiT K={K} {part}: serving ops vs reference ({d})")
        # the guided + unguided pass batched (forward_pair, PRAXIS_BATCH_GUIDANCE) == the two passes
        # in sequence, bitwise (serving ops). The served triton moe_experts does not cover these tiny
        # widths (it takes the reference, whose per-expert GEMMs change with the row count); the routed
        # experts run on flashinfer here (row-independent), and case a checks the served triton op at
        # the batched T against the two separate calls at the real widths.
        ops.select({"praxis.moe_experts": "flashinfer"})
        out = m(*args, **kw)
        text_u = bf(1, 3, 16)
        uncond = m(args[0], text_u, args[2], **kw)
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
        saved = czs.snapshot()
        try:
            # the plain pair with the row batch pinned off (a profile may have turned it on): bitwise
            czs.apply({"PRAXIS_DECODER_ROW_BATCH": False})
            pair = m.forward_pair(args[0], args[1], text_u, args[2], **kw)
            czs.apply({"PRAXIS_DECODER_ROW_BATCH": True})
            pair_rows = m.forward_pair(args[0], args[1], text_u, args[2], **kw)
        finally:
            czs.apply(saved)
        select_all("serving")
        same = [torch.equal(a, b) for a, b in zip(pair, (*out, *uncond))]
        check(all(same), f"b. tiny DiT K={K}: forward_pair (video, action, video_u, action_u) == sequential "
                         f"passes bitwise ({same}) (PRAXIS_DECODER_ROW_BATCH off; the row batch is checked on "
                         f"the next line, served widths in case a decoder_rows and case d)")
        # PRAXIS_DECODER_ROW_BATCH (decoder pair as one [2, N, C] batch): at these tiny widths (C 128)
        # cuBLAS picks other kernels at 2N rows, so a GEMM's rows do not keep their bits
        # (experiments/czeo/rowbatch_tiny_diag.py, job 669); the actions (encoder + expert, untouched)
        # stay bitwise and the video close. Bitwise at the served widths: case a's decoder-block check
        # (and case d end to end).
        same_rows = [torch.equal(a, b) for a, b in zip(pair_rows, (*out, *uncond))]
        dv = [ops.compare(a, b) for a, b in ((pair_rows[0], out[0]), (pair_rows[2], uncond[0]))]
        check(same_rows[1] and same_rows[3] and all(d.cosine > 0.9999 for d in dv),
              f"b. tiny DiT K={K}: forward_pair with PRAXIS_DECODER_ROW_BATCH vs sequential passes: actions bitwise, "
              f"video {dv[0]}, video_u {dv[1]} (bitwise {same_rows})")
        # PRAXIS_EXPERT_STREAM: the action expert on a side stream beside the decoder tower == on the current
        # stream, bitwise (forward, forward_pair, and forward_pair without the guided decoder with and without
        # the unguided one; serving ops; the environment variable forces it on / off)
        if device.type == "cuda":
            saved_env = os.environ.get("PRAXIS_EXPERT_STREAM")
            try:
                got = {}
                for flag in ("0", "1"):
                    os.environ["PRAXIS_EXPERT_STREAM"] = flag
                    got[flag] = (*m(*args, **kw), *m.forward_pair(args[0], args[1], text_u, args[2], **kw),
                                 *m.forward_pair(args[0], args[1], text_u, args[2], decode=False, **kw),
                                 *m.forward_pair(args[0], args[1], text_u, args[2], decode=False,
                                                 decode_uncond=False, act_uncond=False, **kw))
                torch.cuda.synchronize()
            finally:
                if saved_env is None:
                    os.environ.pop("PRAXIS_EXPERT_STREAM", None)
                else:
                    os.environ["PRAXIS_EXPERT_STREAM"] = saved_env
            same_stream = [a is None and b is None or (a is not None and b is not None and torch.equal(a, b))
                           for a, b in zip(got["0"], got["1"])]
            check(all(same_stream), f"b. tiny DiT K={K}: PRAXIS_EXPERT_STREAM on == off, forward and forward_pair "
                                    f"(decode on / off) bitwise ({same_stream})")
    case_skip_dead_video(m, device)
    case_dead_context_rows(m, device)


def case_dead_context_rows(m, device) -> None:
    """PRAXIS_SKIP_DEAD_CONTEXT (idea 170, stage A): in a K = 2 window the decoder runs only [registers | chunk 1]
    (DecoderTower._live_many). Tiny DiT (serving ops, routed experts on flashinfer, the decoder's served-op gate
    lifted: DEAD_CONTEXT_ANY_OPS), one and two conditionings and forward_pair, 2 repeats, 2 input sets: chunk 0's
    velocity zero, the actions bitwise, the live video rows close (the tiny widths' GEMMs change kernels with the row
    count). Bitwise at the served widths: case_dead_context_served_widths (a 2-block decoder of the checkpoint's
    widths on a later call's window) and experiments/czeo/stagea_live_rows.py (the attached model). Under the
    reference ops the live window does not engage (the reference path keeps the whole window)."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components import backbone as bb
    dec = m.backbone.decoder
    saved = czs.snapshot()
    ops.select({"praxis.moe_experts": "flashinfer"})
    try:
        for seed in (1, 2):
            g = torch.Generator(device="cpu").manual_seed(70 + seed)
            K, F, h, w = 2, 3, 8, 8
            bf = lambda *s: torch.randn(*s, generator=g).to(device, torch.bfloat16)   # noqa: E731
            noised, ts = bf(1, 8, K * F, h, w), torch.rand(1, K, generator=g).to(device, torch.bfloat16)
            conds = [bf(1, K * F, h, w, 128), bf(1, K * F, h, w, 128)]
            kw = dict(anchor=bf(1, 8, 1, h, w), clean=bf(1, 8, (K - 1) * F, h, w),
                      noised_actions=torch.randn(1, K * F, 4, generator=g).to(device),
                      action_timestep=torch.rand(1, K, generator=g).to(device),
                      proprio=torch.randn(1, K, 3, generator=g).to(device))
            text, text_u = bf(1, 7, 16), bf(1, 3, 16)
            res = {}
            for on in (False, True):
                czs.apply({"PRAXIS_SKIP_DEAD_CONTEXT": on})
                bb.DEAD_CONTEXT_ANY_OPS[0] = on
                engaged = dec._dead_frames(num_chunks=K, chunk=F, frames=K * F, tpf=4 * h * w, device=device)
                res[on] = dict(
                    engaged=engaged,
                    many=[dec.forward_many(noised=noised, conds=conds, timesteps=ts) for _ in range(2)],
                    one=[dec.forward_many(noised=noised, conds=conds[:1], timesteps=ts) for _ in range(2)],
                    pair=[m.forward_pair(noised, text, text_u, ts, **kw) for _ in range(2)])
            off, on = res[False], res[True]
            live = lambda v: v[:, :, F:]   # noqa: E731
            parts = {
                "engaged": (off["engaged"], on["engaged"]),
                "many_live": all(torch.equal(live(a), live(b)) for r in on["many"] for a, b in zip(off["many"][0], r)),
                "one_live": all(torch.equal(live(off["one"][0][0]), live(r[0])) for r in on["one"]),
                "pair_video_live": all(torch.equal(live(off["pair"][0][i]), live(r[i])) for r in on["pair"] for i in (0, 2)),
                "pair_actions": all(torch.equal(off["pair"][0][i], r[i]) for r in on["pair"] for i in (1, 3)),
                "dead_zero": all(not r[i][:, :, :F].any() for r in on["many"] + on["pair"] for i in range(len(r))
                                 if r[i] is not None and r[i].dim() == 5),
                "shapes": all(a.shape == b.shape for a, b in zip(off["many"][0], on["many"][0])),
            }
            # at these tiny widths (C 128) cuBLAS picks other kernels at the live row count, so a GEMM's rows do
            # not keep their bits (as case b's PRAXIS_DECODER_ROW_BATCH line): the actions (encoder + expert) stay
            # bitwise, the live video rows close; bitwise at the served widths below (and stagea_live_rows.py)
            dv = [ops.compare(live(r[i]), live(off["pair"][0][i])) for r in on["pair"] for i in (0, 2)]
            dv += [ops.compare(live(a), live(b)) for r in on["many"] for a, b in zip(r, off["many"][0])]
            ok = (off["engaged"] == 0 and on["engaged"] == F and parts["pair_actions"] and parts["dead_zero"]
                  and parts["shapes"] and all(d.cosine > 0.9999 for d in dv)
                  and all(torch.equal(a, b) for a, b in zip(on["many"][0], on["many"][1])))
            check(ok, f"b. tiny DiT K=2 input set {seed}: PRAXIS_SKIP_DEAD_CONTEXT decoder on [registers | chunk 1]: "
                      f"actions bitwise, chunk 0 velocity zero, repeats bitwise, live video rows vs the whole window "
                      f"min cos {min(d.cosine for d in dv):.7f} (bitwise {parts})")
        case_dead_context_served_widths(device)
        select_all(None)
        czs.apply({"PRAXIS_SKIP_DEAD_CONTEXT": True})
        bb.DEAD_CONTEXT_ANY_OPS[0] = False
        ref_engaged = dec._dead_frames(num_chunks=2, chunk=3, frames=6, tpf=256, device=device)
        check(ref_engaged == 0, f"b. PRAXIS_SKIP_DEAD_CONTEXT under the reference ops: the decoder keeps the whole "
                                f"window (dead frames {ref_engaged})")
    finally:
        bb.DEAD_CONTEXT_ANY_OPS[0] = False
        czs.apply(saved)
        select_all("serving")


def case_dead_context_served_widths(device) -> None:
    """PRAXIS_SKIP_DEAD_CONTEXT at the served widths and decoder grid: a decoder tower of the checkpoint's widths
    (C 3072, 24 / 8 heads of 128, dense hidden 11520, 128 experts top 8 of hidden 1280, decoder channels 48) with
    two blocks (dense, MoE; seeded random weights) over a later call's window (K = 2 chunks of 6 frames, 7 x 26
    encoder grid: 8740 decoder rows per pass). Live window (4372 rows) == the whole window on chunk 1's velocity
    bitwise, chunk 0's zero; two conditionings (lockstep, and PRAXIS_DECODER_ROW_BATCH's batched pair as served)
    and one; 2 repeats; a second input set; the inputs unchanged. Serving ops."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components import backbone as bb
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.backbone import DecoderTower
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import MoEFeedForward
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig
    select_all("serving")             # the served ops, the decoder's served-op gate in force
    bb.DEAD_CONTEXT_ANY_OPS[0] = False
    arch = PraxisArchConfig(decoder_depth=2, decoder_dense_blocks=(0,))
    gen = torch.Generator(device=device).manual_seed(170)
    with torch.device(device):
        dec = DecoderTower(arch).to(torch.bfloat16)
    for name, p in dec.named_parameters():
        p.data.normal_(0.0, 0.05 if p.dim() == 1 else p.shape[-1] ** -0.5, generator=gen)
    for blk in dec.core.blocks:
        if isinstance(blk.ffn, MoEFeedForward):
            blk.ffn.expert_bias = torch.randn(128, device=device, generator=gen) * 0.01
    for name, b in dec.named_buffers():
        if name.endswith(("freqs", "phases")):
            b.normal_(generator=gen)
    dec.core.pack_modulators()
    saved = czs.snapshot()
    K, F, h, w = 2, 6, 7, 26
    try:
        czs.apply({"PRAXIS_SKIP_DEAD_CONTEXT": True})
        engaged0 = dec._dead_frames(num_chunks=K, chunk=F, frames=K * F, tpf=4 * h * w, device=device)
        dec.settle_dead_context_routes(log=lambda *a, **k: None)
        engaged = dec._dead_frames(num_chunks=K, chunk=F, frames=K * F, tpf=4 * h * w, device=device)
        for seed in (1, 2):
            g = torch.Generator(device=device).manual_seed(1700 + seed)
            bf = lambda *s, std=1.0: (torch.randn(*s, device=device, generator=g) * std).to(torch.bfloat16)  # noqa: E731
            noised = bf(1, 192, K * F, h, w)
            conds = [bf(1, K * F, h, w, 3072, std=0.5), bf(1, K * F, h, w, 3072, std=0.5)]
            ts = torch.tensor([[0.93, 0.93]], device=device).to(torch.bfloat16)
            snap = [noised.clone(), *[c.clone() for c in conds]]
            for row_batch in (False, True):
                czs.apply({"PRAXIS_DECODER_ROW_BATCH": row_batch, "PRAXIS_DECODER_ROW_BATCH_MAX_ROWS": 6144})
                res = {}
                for on in (False, True):
                    czs.apply({"PRAXIS_SKIP_DEAD_CONTEXT": on})
                    res[on] = ([dec.forward_many(noised=noised, conds=conds, timesteps=ts) for _ in range(2)],
                               [dec.forward_many(noised=noised, conds=conds[:1], timesteps=ts) for _ in range(2)])
                torch.cuda.synchronize()
                live = lambda v: v[:, :, F:]   # noqa: E731
                (m_off, o_off), (m_on, o_on) = res[False], res[True]
                parts = {"pair_live": all(torch.equal(live(a), live(b)) for r in m_on for a, b in zip(r, m_off[0])),
                         "one_live": all(torch.equal(live(r[0]), live(o_off[0][0])) for r in o_on),
                         "dead_zero": all(not v[:, :, :F].any() for r in m_on + o_on for v in r),
                         "off_repeat": torch.equal(m_off[0][0], m_off[1][0]),
                         "shapes": all(a.shape == b.shape for a, b in zip(m_on[0], m_off[0])),
                         "inputs_unchanged": all(torch.equal(a, b) for a, b in zip([noised, *conds], snap))}
                d = ops.compare(live(m_on[0][0]), live(m_off[0][0]))
                check(engaged0 in (0, F) and engaged == F and all(parts.values()),
                      f"b. served-width decoder (2 blocks, 8740 -> 4372 rows/pass) input set {seed}, row batch "
                      f"{row_batch}: PRAXIS_SKIP_DEAD_CONTEXT live window == the whole window on chunk 1 bitwise, "
                      f"chunk 0 velocity zero, 2 repeats, one and two conditionings {parts} ({d})")
    finally:
        czs.apply(saved)
        del dec
        torch.cuda.empty_cache()


def case_skip_dead_video(m, device) -> None:
    """PRAXIS_SKIP_DEAD_VIDEO (sample_window_joint need_video=False): the last step skips its decoders and,
    at action guidance 1.0, its unguided pass; the actions stay bitwise those of the full step. At
    cfg_scale 2.0 the unguided action pass still runs at the last step (batched and in sequence)."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import Window, dit_velocity
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sampler import SamplerSettings, sample_window_joint
    ops.select({"praxis.moe_experts": "flashinfer"})   # row-independent at the tiny widths (see above)
    try:
        for K in (1, 2):
            g = torch.Generator(device="cpu").manual_seed(10 + K)
            F, h, w = 3, 8, 8
            bf = lambda *s: torch.randn(*s, generator=g).to(device, torch.bfloat16)   # noqa: E731
            window = Window(anchor=bf(1, 8, 1, h, w), clean=None if K == 1 else bf(1, 8, (K - 1) * F, h, w),
                            proprio=torch.randn(1, K, 3, generator=g).to(device), num_chunks=K)
            text, text_u = bf(1, 7, 16), bf(1, 3, 16)
            nv = torch.randn(1, 8, K * F, h, w, generator=g).to(device)
            na = torch.randn(K * F, 4, generator=g).to(device)
            for cfg in (1.0, 2.0):
                for batched in (False, True):
                    sampler = SamplerSettings(num_steps=2, t_shift=12.5, cfg_scale=cfg, cfg_video_scale=4.0)
                    res, logs = {}, {}
                    for need in (True, False):
                        log: list = []

                        def fwd(*a, **k):
                            log.append(("fwd", k["decode"], k["act"]))
                            return m(*a, **k)

                        def pair(*a, **k):
                            log.append(("pair", k.get("decode", True), k["decode_uncond"], k["act_uncond"]))
                            return m.forward_pair(*a, **k)

                        vel = dit_velocity(fwd, window, pair_forward=pair if batched else None)
                        res[need] = sample_window_joint(velocity=vel, noise_video=nv, noise_action=na,
                                                        settings=sampler, text=text, text_uncond=text_u,
                                                        need_video=need)
                        logs[need] = log
                    tag = f"b. tiny DiT K={K} cfg_scale {cfg} {'batched' if batched else 'sequential'}"
                    last = logs[False][1 if batched else 2:]   # step 0: one pair, or two passes in sequence
                    if cfg == 1.0:
                        want = [("fwd", False, True)]
                    elif batched:
                        want = [("pair", False, False, True)]
                    else:
                        want = [("fwd", False, True), ("fwd", False, True)]
                    check(torch.equal(res[True][1], res[False][1]) and res[False][0] is None and last == want,
                          f"{tag}: need_video False actions bitwise == need_video True, video None, last-step "
                          f"passes {last} (want {want}); full step {logs[True]}")
    finally:
        select_all("serving")


def case_components(models: Path, device) -> None:
    text_dir, vae_dir = models / "Qwen3.5-2B", models / "Wan2.2-TI2V-5B-Diffusers"
    if not (text_dir / "config.json").is_file() or not (vae_dir / "vae" / "config.json").is_file():
        print(f"SKIP c. components: {text_dir} or {vae_dir}/vae missing")
        return
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.text_encoder import PraxisTextEncoder, language_weights
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.vae import PraxisVae
    t0 = time.monotonic()
    te = PraxisTextEncoder.from_pretrained(text_dir, device=device)
    s1 = te.encode("pick up the red cube and put it in the bowl")
    check(s1.shape[0] == 1 and s1.shape[-1] == 2048, f"c. text encoder states {tuple(s1.shape)}")
    vae = PraxisVae.from_pretrained(vae_dir / "vae", device=device)
    g = torch.Generator(device="cpu").manual_seed(0)
    frames = (torch.rand(1, 3, 5, 192, 320, generator=g) * 255).to(device)
    z = vae.encode(frames)
    check(z.shape == (1, 192, 2, 6, 10), f"c. VAE encode latent {tuple(z.shape)}")
    out = vae.decode(z)
    check(out.dtype == torch.uint8 and out.shape[1:] == (3, 192, 320), f"c. VAE decode frames {tuple(out.shape)}")
    # the fused conv-input impls (praxis.vae_encode / vae_decode "fused") vs the reference: bitwise
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.vae_fused import vae_encode_fused, vae_decode_fused
    z1 = vae.encode(frames[:, :, :1])
    check(torch.equal(vae_encode_fused(vae, frames), z) and torch.equal(vae_encode_fused(vae, frames[:, :, :1]), z1)
          and torch.equal(vae_encode_fused(vae, frames), z),
          "c. VAE encode fused == reference (5 frames and 1 frame; repeat equal)")
    check(torch.equal(vae_decode_fused(vae, z), out) and torch.equal(vae_decode_fused(vae, z), out),
          "c. VAE decode fused == reference (uint8 frames; repeat equal)")
    # keep_last: the last frames only, skipping the decoder work none of them depends on: bitwise the full
    # decode's last frames, for every cut (inside a latent, on a latent boundary, all frames)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.components import vae_decode_ref
    z4 = vae.encode((torch.rand(1, 3, 13, 192, 320, generator=g) * 255).to(device))
    full = vae.decode(z4)
    cuts = (1, 3, 4, 5, 8, 11, 12, 13)
    same = [torch.equal(vae_decode_fused(vae, z4, keep_last=k), full[-k:])
            and torch.equal(vae_decode_ref(vae, z4, keep_last=k), full[-k:]) for k in cuts]
    check(full.shape[0] == 13 and all(same) and torch.equal(vae_decode_fused(vae, z4), full),
          f"c. VAE decode keep_last (fused and reference) == full decode's last frames, cuts {cuts}: {same}")
    # the decoder's 14x52-level pass over all latents (decode_pass_a) vs one pass per latent: bitwise, every cut
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import vae_fused as _vf
    _vf.DEC_PASS_A = False
    try:
        off = [vae_decode_fused(vae, z4, keep_last=k) for k in cuts] + [vae_decode_fused(vae, z4)]
    finally:
        _vf.DEC_PASS_A = True
    on = [vae_decode_fused(vae, z4, keep_last=k) for k in cuts] + [vae_decode_fused(vae, z4)]
    check(all(torch.equal(a, b) for a, b in zip(on, off)),
          f"c. VAE decoder pass A (conv_in, mid, up0 resnets over {z4.shape[2]} latents) == per-latent passes, "
          f"cuts {cuts} and full")
    # the batched encoder schedule: the chunks after the first run segments >= ENC_BATCH_FROM as one pass, each
    # conv on cudnn's own pick, main's per-chunk engine config pinned, or per chunk (decided once per shape)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.vae_fused import _BATCHED
    f13 = (torch.rand(1, 3, 13, 192, 320, generator=g) * 255).to(device)
    z13 = vae.encode(f13)
    enc13 = [vae_encode_fused(vae, f13) for _ in range(3)]
    hows = [h if isinstance(h, str) else "pinned" for m in vae.model.modules()
            for h in (getattr(m, _BATCHED, None) or {}).values()]
    check(z13.shape[2] == 4 and all(torch.equal(e, z13) for e in enc13) and len(hows) > 0,
          f"c. VAE encode fused, 3 chunks batched == reference (3 repeats); batched convs "
          f"{ {k: hows.count(k) for k in sorted(set(hows))} }")
    # the fused convs run channels-last (NDHWC buffer and fp16 weight, NCDHW output with bias / residual added)
    # wherever that is bitwise main's; each conv checks it once per input shape
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.vae_fused import _CHECKED, _FP16
    seen = [ok for m in vae.model.modules() for ok in (getattr(m, _CHECKED, None) or {}).values()]
    w16s = [getattr(m, _FP16)[0] for m in vae.model.modules() if getattr(m, _FP16, None) is not None]
    check(len(seen) > 0 and sum(seen) > 0 and all(w.is_contiguous(
        memory_format=torch.channels_last_3d if w.dim() == 5 else torch.channels_last) for w in w16s),
          f"c. VAE fused convs channels-last on {sum(seen)}/{len(seen)} conv shapes (fp16 weights NDHWC / NHWC)")
    # split Cout (idea 78): the encoder's down-block-1 convs (Cout 320 at 56x208) run as two pinned cudnn convs over
    # output-channel slices [0:256] + [256:320] of one channels-last output where that is bitwise main's conv; here
    # at the served buffer shapes (4-frame chunk, first frame), each conv's first sight (decides) and served call
    # vs main's NCDHW conv, with and without residual
    blk1 = vae.model.encoder.down_blocks[1]
    sc = []
    for conv, shape in ((blk1.resnets[0].conv1, (1, 160, 6, 58, 210)), (blk1.resnets[1].conv2, (1, 320, 6, 58, 210)),
                        (blk1.resnets[1].conv2, (1, 320, 3, 58, 210))):
        buf = torch.randn(shape, generator=g).to(device, torch.float16).contiguous(memory_format=torch.channels_last_3d)
        w16_, b16_ = _vf._fp16_params(conv, shape[1])
        resid = torch.randn((1, conv.weight.shape[0], shape[2] - 2, 56, 208), generator=g).to(device, torch.float16)
        want = [_vf._conv_main(conv, buf, w16_, b16_, r) for r in (None, resid)]
        got = [_vf._conv(conv, buf, r) for r in (None, resid, None, resid)]
        sc.append((list(shape), _vf._split_plan(conv, buf) is not None,
                   all(torch.equal(a, want[i % 2]) for i, a in enumerate(got))))
    del buf, resid, want, got
    check(all(k and eq for _, k, eq in sc),
          f"c. VAE encoder split-Cout convs (256 + 64 output channels, pinned cudnn configs) == main's conv at served "
          f"shapes, first sight and served call, residual off / on: (shape, kept, equal) {sc}")
    # the decoder's resample path (time_conv + nearest x2 + Conv2d + DupUp3D shortcut add, one gather in and one
    # epilogue out): its convs met their shapes in the decodes above (bitwise == reference there)
    ups = [u.upsampler for u in vae.model.decoder.up_blocks if u.upsampler is not None]
    up_seen = [ok for u in ups for m in (getattr(u, "time_conv", None), u.resample[1]) if m is not None
               for ok in (getattr(m, _CHECKED, None) or {}).values()]
    check(len(ups) > 0 and len(up_seen) > 0 and sum(up_seen) > 0,
          f"c. VAE decoder resample path fused: channels-last on {sum(up_seen)}/{len(up_seen)} upsampler conv shapes")
    # the fused convs hold their padded input buffers across passes and calls (the causal cache is a view of the
    # last two frames): a call reads nothing a previous call left there. NaN in everything a call rewrites (all of
    # a norm buffer; a pad_cast buffer's cache frames and data interior; its border and padded channels stay zero
    # by construction), then the outputs again, interleaved with another input
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.vae_fused import _BUFS, CACHE_T
    pad_owners = {id(vae.model.encoder.conv_in): 12, id(vae.model.decoder.conv_in): None}
    held = [(m, b) for m in vae.model.modules() for b in (getattr(m, _BUFS, None) or {}).values()]
    for m, b in held:
        if id(m) in pad_owners:
            b[:, :, :CACHE_T].fill_(float("nan"))
            b[:, : pad_owners[id(m)], CACHE_T:, 1:-1, 1:-1].fill_(float("nan"))
        else:
            b.fill_(float("nan"))
    z4b = vae.encode((torch.rand(1, 3, 13, 192, 320, generator=g) * 255).to(device))
    fullb = vae.decode(z4b)
    same = (torch.equal(vae_encode_fused(vae, frames), z) and torch.equal(vae_decode_fused(vae, z4b, keep_last=5),
                                                                          fullb[-5:])
            and torch.equal(vae_decode_fused(vae, z4, keep_last=5), full[-5:]) and torch.equal(vae_decode_fused(vae, z), out)
            and torch.equal(vae_encode_fused(vae, frames[:, :, :1]), z1))
    check(len(held) > 0 and same,
          f"c. VAE fused held conv buffers ({len(held)}): NaN-poisoned between calls, outputs == reference, "
          f"interleaved inputs")
    # single-pass conv inputs (S1): the norm's denominator computed in-kernel in torch's vector_norm order (ATen's
    # reduce config replayed per shape / layout), kept per input shape only where bitwise main's two-kernel path;
    # here at served decoder shapes with 16 and 7 blocks per output (the latter a permuted view), with a cache
    norm = next(m for m in vae.model.modules() if type(m).__name__ == "WanRMS_norm" and m.gamma.shape[0] == 1024)
    xs = [(torch.randn(1, 1024, 2, 28, 104, generator=g) * 3).to(device, torch.float16),
          (torch.randn(1, 4, 1024, 56, 208, generator=g) * 3).to(device, torch.float16).permute(0, 2, 1, 3, 4)]
    res = []
    for x in xs:
        cache = (torch.randn(1, 1024, 2, x.shape[3] + 2, x.shape[4] + 2, generator=g)).to(device, torch.float16)
        key = _vf._sp_key(tuple(x.shape), tuple(x.stride()), x.data_ptr(), x.device)
        _vf._S1 = False
        try:
            mb, mn = _vf.norm_silu_pad(x, norm, cache)
        finally:
            _vf._S1 = True
        outs = [_vf.norm_silu_pad(x, norm, cache) for _ in range(2)]   # first sight (guard), then the served path
        res.append((None if key is None else key[-1], None if key is None else _vf._NORM_CHECKED.get(key),
                    all(torch.equal(b, mb) and torch.equal(n, mn) for b, n in outs)))
    del xs, outs, mb, mn
    check(all(o is not None and k is True and eq for o, k, eq in res),
          f"c. VAE single-pass conv input == main's vector_norm + chain (buffer and next cache), (order, kept, "
          f"equal): {res}; single pass kept on {sum(_vf._NORM_CHECKED.values())}/{len(_vf._NORM_CHECKED)} shapes")
    # idea 198 (PRAXIS_VAE_NORM_V2): the single pass's V2 tiling at served decoder shapes in its table (up3, up2,
    # up2's res0 norm1 as a permuted view), V2 on == V2 off == main's two-kernel path (buffer and next cache)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as _czs156
    prev_v2 = _czs156.PRAXIS_VAE_NORM_V2
    res2 = []
    try:
        for C, T, Hh, Ww, perm in ((256, 4, 112, 416, False), (512, 4, 56, 208, False), (1024, 4, 56, 208, True)):
            norm = next(m for m in vae.model.modules() if type(m).__name__ == "WanRMS_norm" and m.gamma.shape[0] == C)
            if perm:
                x = (torch.randn(1, T, C, Hh, Ww, generator=g) * 3).to(device, torch.float16).permute(0, 2, 1, 3, 4)
            else:
                x = (torch.randn(1, C, T, Hh, Ww, generator=g) * 3).to(device, torch.float16)
            cache = (torch.randn(1, C, 2, Hh + 2, Ww + 2, generator=g)).to(device, torch.float16)
            _vf._S1 = False
            try:
                mb, mn = _vf.norm_silu_pad(x, norm, cache)
            finally:
                _vf._S1 = True
            outs = {}
            for v2 in (True, False):
                _czs156.apply({"PRAXIS_VAE_NORM_V2": v2})
                outs[v2] = [_vf.norm_silu_pad(x, norm, cache) for _ in range(2)]
            res2.append(((C, T, Hh, Ww), _vf._sp.v2_config(C, T, Hh, Ww) is not None,
                         all(torch.equal(b, mb) and torch.equal(n, mn) for v in outs.values() for b, n in v)))
            del x, cache, mb, mn, outs
    finally:
        _czs156.apply({"PRAXIS_VAE_NORM_V2": prev_v2})
    check(all(t and eq for _, t, eq in res2),
          f"c. VAE single-pass V2 tiling (idea 198) on == off == main's vector_norm + chain: (shape, in table, equal) "
          f"{res2}")
    # residual blocks hand conv1's raw channels-last output to conv2's single-pass input (S3: bias added in-kernel,
    # never written NCDHW): the fused encodes / decodes above are the reference's bits with it on
    check(len(_vf._S3_CHECKED) > 0 and all(_vf._S3_CHECKED.values()),
          f"c. VAE conv1 -> conv2 raw hand-off kept on {sum(_vf._S3_CHECKED.values())}/{len(_vf._S3_CHECKED)} shapes "
          f"(each checked once against main's NCDHW tensor)")
    # a pass's first chunk / latent (cache None, one frame): convs run on the data frame alone with the weight's
    # last temporal tap where that was found bitwise main's 3-tap conv (per conv and buffer shape); on == off
    on = [vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13),
          vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z)]
    _vf._TAP1 = False
    try:
        off = [vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13),
               vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z)]
    finally:
        _vf._TAP1 = True
    rep = _vf.tap1_report(vae.model)
    check(all(torch.equal(a, b) for a, b in zip(on, off)) and torch.equal(on[0], z1) and torch.equal(on[1], z),
          f"c. VAE first-pass 1-tap convs == main's 3-tap convs (encodes 1/5/13 frames, decodes): plans {rep}")
    # idea 124: the decoder's residual-block conv2 at up blocks 1-3 (the served buffer shapes) as the CUTLASS K64 conv
    # whose epilogue adds bias + residual and stores NCDHW (kernels/vae_cutlass.py), kept per conv and shape where its
    # first sight is torch.equal with main's path: first sight and served calls vs main's NCDHW conv, residual on /
    # off; and the fused decodes / encodes above with it on == off
    dec = vae.model.decoder
    cc = []
    saved_cut = _vf.CUTLASS_CONV
    _vf.CUTLASS_CONV = True
    try:
        for conv, shape, tc in ((dec.up_blocks[2].resnets[1].conv2, (1, 512, 6, 58, 210), False),
                                (dec.up_blocks[2].resnets[2].conv2, (1, 512, 6, 58, 210), True),
                                (dec.up_blocks[3].resnets[1].conv2, (1, 256, 6, 114, 418), False)):
            buf = torch.randn(shape, generator=g).to(device, torch.float16).contiguous(
                memory_format=torch.channels_last_3d)
            w16_, b16_ = _vf._fp16_params(conv, shape[1])
            co, t_, h_, w_ = conv.weight.shape[0], shape[2] - 2, shape[3] - 2, shape[4] - 2
            resid = torch.randn((1, co, t_, h_, w_), generator=g).to(device, torch.float16)
            if tc:   # a [t][c]-ordered residual (an upsampler's output layout): contiguous H x W planes only
                resid = resid.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
            want = [_vf._conv_main(conv, buf, w16_, b16_, r) for r in (resid, None)]
            got = [_vf._conv(conv, buf, r) for r in (resid, None, resid, None)]
            kept = (getattr(conv, _vf._CUTLASS, None) or {}).get(tuple(shape))
            cc.append((list(shape), kept, all(torch.equal(a, want[i % 2]) for i, a in enumerate(got))))
            del buf, resid, want, got
        on = [vae_encode_fused(vae, frames), vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z)]
    finally:
        _vf.CUTLASS_CONV = saved_cut
    _vf.CUTLASS_CONV = False
    try:
        off = [vae_encode_fused(vae, frames), vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z)]
    finally:
        _vf.CUTLASS_CONV = saved_cut
    check(all(k is not None and eq for _, k, eq in cc) and all(torch.equal(a, b) for a, b in zip(on, off)),
          f"c. VAE decoder conv2 CUTLASS K64 + NCDHW epilogue == main's conv at served shapes, first sight and served "
          f"calls, residual on / off: (shape, config kept, equal) {cc}; fused encode / decodes on == off")
    # zero-padding convs and AvgDown3D (idea 106): 1x1x1 shortcuts as a GEMM from the input's frames (bias formed
    # in conv2's _finish_cl epilogue, or materialized first for the CUTLASS conv2 / main's conv) or the conv without
    # F.pad's clone, the encoder's time convs and AvgDown3D without the zero pad, the shortcut after conv1's
    # dead-latent check; each form kept per input key only where its first sight is torch.equal with main's module.
    # (1) up2 / up3 res0 at the served shapes: shortcut ((b,t,c,h,w) input) + conv2 == main's module + main's conv,
    # CUTLASS conv2 on and off; (2) fused encodes / decodes on == off (main's diffusers modules), twice each, with
    # the CUTLASS conv2 on and off
    sc_pairs = []
    saved_cut = _vf.CUTLASS_CONV
    try:
        for ub, ci, hw in ((2, 1024, (56, 208)), (3, 512, (112, 416))):
            blk = dec.up_blocks[ub].resnets[0]
            co = blk.conv2.weight.shape[0]
            x = torch.randn((1, 4, ci, *hw), generator=g).to(device, torch.float16).permute(0, 2, 1, 3, 4)
            buf = torch.randn((1, co, 6, hw[0] + 2, hw[1] + 2), generator=g).to(device, torch.float16).contiguous(
                memory_format=torch.channels_last_3d)
            w16_, b16_ = _vf._fp16_params(blk.conv2, co)
            for cut in (True, False):
                _vf.CUTLASS_CONV = cut
                with torch.autocast("cuda", dtype=torch.float16):
                    h_main = blk.conv_shortcut(x)
                    want = _vf._conv_main(blk.conv2, buf, w16_, b16_, h_main)
                    got = [_vf._conv(blk.conv2, buf, _vf._zero_pad_conv(blk.conv_shortcut, x, lazy=True))
                           for _ in range(3)]   # first sight (main's output), then the kept form
                sc_pairs.append((ub, cut, all(torch.equal(a, want) for a in got)))
            del x, buf, h_main, want, got
        sc_rows = []
        for cut in (True, False):
            _vf.CUTLASS_CONV = cut
            sc_on = [[vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames),
                      vae_encode_fused(vae, f13), vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z4),
                      vae_decode_fused(vae, z)] for _ in range(2)]
            _vf.SHORTCUT_FAST = False
            try:
                sc_off = [vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames),
                          vae_encode_fused(vae, f13), vae_decode_fused(vae, z4, keep_last=5),
                          vae_decode_fused(vae, z4), vae_decode_fused(vae, z)]
            finally:
                _vf.SHORTCUT_FAST = True
            sc_rows.append((cut, all(torch.equal(a, b) for r in sc_on for a, b in zip(r, sc_off))
                            and torch.equal(sc_off[1], z) and torch.equal(sc_off[4], full)))
            del sc_on, sc_off
    finally:
        _vf.CUTLASS_CONV = saved_cut
        _vf.SHORTCUT_FAST = True
    sc_rep = _vf.sc_report(vae.model)
    check(all(eq for *_, eq in sc_pairs) and all(eq for _, eq in sc_rows)
          and any(f != "main" for d in sc_rep.values() for f in d),
          f"c. VAE zero-pad convs / 1x1x1 shortcut GEMMs / AvgDown3D (idea 106) == main's modules: up2/up3 res0 "
          f"shortcut + conv2 (block, cutlass, equal) {sc_pairs}; encodes 1/5/13 frames + decodes, 2 repeats, on == "
          f"off (cutlass, equal) {sc_rows}; forms {sc_rep}")
    # the encoder down blocks' x + AvgDown3D(x_copy) as one Triton kernel (idea 112, AVG_ADD_FUSED): fused
    # encodes 1/5/13 frames on (first sight, then the kept kernel) == off (main's expression), twice each
    aa_ok = True
    try:
        _vf.AVG_ADD_FUSED = True
        aa_on = [[vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13)]
                 for _ in range(3)]
        _vf.AVG_ADD_FUSED = False
        aa_off = [vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13)]
        aa_ok = all(torch.equal(a, b) and a.stride() == b.stride() for r in aa_on for a, b in zip(r, aa_off))
        del aa_on, aa_off
    finally:
        _vf.AVG_ADD_FUSED = True
    aa_rep = _vf.sc_report(vae.model).get("AvgDown3D+add", {})
    check(aa_ok and aa_rep.get("triton", 0) > 0,
          f"c. VAE encoder x + AvgDown3D(x_copy) Triton kernel (idea 112) == main's expression: encodes 1/5/13 "
          f"frames, 3 repeats, on == off {aa_ok}; forms {aa_rep}")
    # down block 0's downsample2d on the Triton channels-last padded gather (idea 243, PRAXIS_VAE_DS_GATHER): fused
    # encodes 1/5/13 frames on (first sight, then the kept gather) == off (main's module), 3 repeats
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as _s243
    dg_saved = bool(getattr(_s243, "PRAXIS_VAE_DS_GATHER", False))
    dg_ok = True
    try:
        _s243.apply({"PRAXIS_VAE_DS_GATHER": True})
        dg_on = [[vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13)]
                 for _ in range(3)]
        _s243.apply({"PRAXIS_VAE_DS_GATHER": False})
        dg_off = [vae_encode_fused(vae, frames[:, :, :1]), vae_encode_fused(vae, frames), vae_encode_fused(vae, f13)]
        dg_ok = all(torch.equal(a, b) and a.stride() == b.stride() for r in dg_on for a, b in zip(r, dg_off))
        del dg_on, dg_off
    finally:
        _s243.apply({"PRAXIS_VAE_DS_GATHER": dg_saved})
    dg_kept = sum(1 for m in vae.model.modules() for v in (getattr(m, _vf._DSG, None) or {}).values() if v)
    check(dg_ok and dg_kept > 0,
          f"c. VAE encoder downsample2d channels-last padded gather (idea 243) == main's module: encodes 1/5/13 "
          f"frames, 3 repeats, on == off {dg_ok}; kept keys {dg_kept}")
    # held causal-conv buffers as rings (PRAXIS_VAE_RING, idea 128): each chained pass reads a window of the conv's
    # ring, its cache frames already in place; == the plain held buffers (ring off) bitwise, 1-tap plans unchanged;
    # the rings dropped afterwards (back to the plain held buffers)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as _czs
    _snap = _czs.snapshot()
    _czs.apply({"PRAXIS_VAE_RING": 0})
    ring_off = [vae_encode_fused(vae, f13), vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z),
                vae_encode_fused(vae, frames)]
    _czs.apply({"PRAXIS_VAE_RING": 3, "PRAXIS_VAE_RING_MAX_MIB": 0.0})
    try:
        ring_on = [[vae_encode_fused(vae, f13), vae_decode_fused(vae, z4, keep_last=5), vae_decode_fused(vae, z),
                    vae_encode_fused(vae, frames)] for _ in range(2)]
        ring_rep = _vf.ring_report(vae.model)
        rep2 = _vf.tap1_report(vae.model)
    finally:
        _czs.apply({k: _snap[k] for k in ("PRAXIS_VAE_RING", "PRAXIS_VAE_RING_MAX_MIB")})
        for m in vae.model.modules():
            bufs = getattr(m, _BUFS, None) or {}
            for k in [k for k, b in bufs.items() if b.shape[2] != k[1] + CACHE_T]:
                del bufs[k]
    check(ring_rep["ring_mib"] > 0 and rep2 == rep
          and all(torch.equal(a, b) for r in ring_on for a, b in zip(r, ring_off)),
          f"c. VAE held conv buffers as rings (k 3) == plain held buffers bitwise (encode 13 frames, decodes, 2 "
          f"repeats); rings {ring_rep['rings']}; 1-tap plans unchanged")
    # idea 159: the encoder's convs at the later call's 4-frame chunk shapes (conv_in 16 -> 160, down block 0
    # 160 -> 160, down block 1 160 / 320 -> 320) as stock CUTLASS launches over Cout parts (kernels/vae_cutlass.py
    # ENC_PLANS), kept per conv, buffer and site where the first sight is torch.equal with main's conv: first sight
    # and served calls vs main's NCDHW conv at the raw conv1 hand-off and the finish sites (residual on where the
    # block adds one); and a 224x832 encode (first frame + one 4-frame chunk) on == off == reference. (After the
    # ring check: its 224x832 encode adds 1-tap plans, which that check holds fixed.)
    enc_m = vae.model.encoder
    eb0, eb1 = enc_m.down_blocks[0], enc_m.down_blocks[1]
    ec = []
    saved_enc = _vf.CUTLASS_ENC
    _vf.CUTLASS_ENC = True
    try:
        for conv, shape, raw, with_res in ((enc_m.conv_in, (1, 16, 6, 114, 418), False, False),
                                           (eb0.resnets[0].conv1, (1, 160, 6, 114, 418), True, False),
                                           (eb0.resnets[1].conv2, (1, 160, 6, 114, 418), False, True),
                                           (eb1.resnets[0].conv1, (1, 160, 6, 58, 210), True, False),
                                           (eb1.resnets[0].conv2, (1, 320, 6, 58, 210), False, True),
                                           (eb1.resnets[1].conv1, (1, 320, 6, 58, 210), True, False)):
            buf = torch.randn(shape, generator=g).to(device, torch.float16).contiguous(
                memory_format=torch.channels_last_3d)
            if shape[1] == 16:
                buf[:, 12:].zero_()   # conv_in's padded input channels (pad_cast16)
            w16_, b16_ = _vf._fp16_params(conv, shape[1])
            resid = None
            if with_res:
                resid = torch.randn((1, conv.weight.shape[0]) + tuple(s - 2 for s in shape[2:]),
                                    generator=g).to(device, torch.float16)
            want = _vf._conv_main(conv, buf, w16_, b16_, resid)
            got = [_vf._as_tensor(_vf._conv(conv, buf, resid, raw)) for _ in range(3)]   # first sight, then served
            site = "raw" if raw else "finish"
            kept = (getattr(conv, _vf._CUTLASS_ENC, None) or {}).get((tuple(shape), site))
            ec.append((list(shape), site + ("+res" if with_res else ""), kept is not None,
                       all(a is not None and torch.equal(a, want) for a in got)))
            del buf, resid, want, got
        clip5 = (torch.rand(1, 3, 5, 224, 832, generator=g) * 255).to(device)
        z5 = vae.encode(clip5)
        on5 = [vae_encode_fused(vae, clip5) for _ in range(2)]
    finally:
        _vf.CUTLASS_ENC = saved_enc
    _vf.CUTLASS_ENC = False
    try:
        off5 = vae_encode_fused(vae, clip5)
    finally:
        _vf.CUTLASS_ENC = saved_enc
    check(all(k and eq for *_, k, eq in ec) and all(torch.equal(o, z5) for o in on5) and torch.equal(off5, z5),
          f"c. VAE encoder convs CUTLASS (Cout parts, K tile = cudnn's) == main's conv at served chunk shapes, first "
          f"sight and served calls: (shape, site, kept, equal) {ec}; encode 5x224x832 on == off == reference; "
          f"plans {_vf.cutlass_enc_report(vae.model)}")
    del clip5, z5, on5, off5
    # CUDA graphs of praxis.vae_encode (idea 162) at the served shapes (first call 1 frame, later call 21 frames,
    # 224x832): built after the eager first sights, replays (interleaved, twice each) == the eager body (off).
    # Runs after the ring check above (which drops its rings), so no captured graph reads a dropped held buffer.
    if device.type == "cuda":
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as _cz
        prev = _cz.PRAXIS_VAE_ENC_GRAPH
        fs = [(torch.rand(1, 3, t, 224, 832, generator=g) * 255).round().to(device) for t in (1, 21)]
        prev_fold = _cz.PRAXIS_VAE_ENC_FOLD
        _cz.apply({"PRAXIS_VAE_ENC_GRAPH": (), "PRAXIS_VAE_ENC_FOLD": False})
        try:
            eager = [vae_encode_fused(vae, f) for f in fs]   # graph off: main's eager path (first sights here)
            ref1 = vae.encode(fs[0])
            # idea 177: the first frame folded into the batched 14x52 tail (PRAXIS_VAE_ENC_FOLD) == main's
            # schedule bitwise (first sight at each new shape, then the planned path), 1 / 5 / 13 / 21 frames
            ins = [frames[:, :, :1], frames, f13, fs[1]]
            want = [vae_encode_fused(vae, t) for t in ins]
            _cz.apply({"PRAXIS_VAE_ENC_FOLD": True})
            fold = [vae_encode_fused(vae, t) for t in ins for _ in range(2)]
            check(all(torch.equal(a, want[i // 2]) for i, a in enumerate(fold)) and torch.equal(want[3], eager[1]),
                  f"c. VAE encode first frame folded into the batched tail (fold on) == main's schedule (off), "
                  f"{[t.shape[2] for t in ins]} frames, first sight and planned path")
            del ins, want, fold
            # idea 143 (PRAXIS_VAE_PIN_SMALLM): the small-M batched convs (decoder pass A over 12 latents at 14x52,
            # the folded encoder tail at n = 6) on the pinned table's configs == main's per-chunk pick (off), at the
            # served shapes (21-frame encode, fold on; decode of 12 latents, keep_last 24), first sight and planned
            # path; decisions reset before each arm
            def _reset_batched():
                for m in vae.model.modules():
                    p = getattr(m, _vf._BATCHED, None)
                    if p:
                        p.clear()
            prev_pin = _cz.PRAXIS_VAE_PIN_SMALLM
            z12 = torch.cat([vae_encode_fused(vae, fs[1]), vae_encode_fused(vae, fs[1].flip(2))], 2)
            arms, kept = {}, 0
            try:
                for pin_on in (False, True):
                    _cz.apply({"PRAXIS_VAE_PIN_SMALLM": pin_on})
                    _reset_batched()
                    arms[pin_on] = [o for _ in range(2) for o in (vae_encode_fused(vae, fs[1]),
                                                                    vae_decode_fused(vae, z12, keep_last=24))]
                    if pin_on:
                        kept = sum(1 for m in vae.model.modules() for h in (getattr(m, _vf._BATCHED, None) or
                                                                             {}).values()
                                   if getattr(h, "smallm", False))
            finally:
                _cz.apply({"PRAXIS_VAE_PIN_SMALLM": prev_pin})
                _reset_batched()
            check(kept == 20 and all(torch.equal(a, b) for a, b in zip(arms[True], arms[False])),
                  f"c. VAE small-M batched convs on the pinned table (pin on, {kept}/20 kept) == main's per-chunk "
                  f"pick (off): 21-frame encode and 12-latent decode (keep_last 24), first sight and planned path")
            del z12, arms
            # idea 178 (PRAXIS_VAE_PIN_TAP1): the zero-cache 1-frame convs at 28x104 (down block 2) on the pinned
            # 1-tap table's configs == main's 3-tap conv (off), 1-frame and 21-frame encodes (fold on), first sight
            # and planned path; 1-tap plans fresh before each arm (the earlier plans held alive: a captured graph
            # may launch their pinned convs)
            _owners = [m for m in vae.model.modules() if getattr(m, _vf._TAP1_PLANS, None) is not None]
            _HELD_TAP1_PLANS.extend(getattr(m, _vf._TAP1_PLANS) for m in _owners)

            def _fresh_tap1():
                for m in vae.model.modules():
                    if getattr(m, _vf._TAP1_PLANS, None) is not None:
                        _HELD_TAP1_PLANS.append(getattr(m, _vf._TAP1_PLANS))
                        object.__setattr__(m, _vf._TAP1_PLANS, {})
            prev_t1 = _cz.PRAXIS_VAE_PIN_TAP1
            arms, kept_t1 = {}, 0
            try:
                for pin_on in (False, True):
                    _cz.apply({"PRAXIS_VAE_PIN_TAP1": pin_on})
                    _fresh_tap1()
                    arms[pin_on] = [vae_encode_fused(vae, f) for _ in range(2) for f in fs]
                    if pin_on:
                        kept_t1 = sum(len(v) for v in _vf.tap1_report(vae.model)["pinned"].values())
            finally:
                _cz.apply({"PRAXIS_VAE_PIN_TAP1": prev_t1})
                _fresh_tap1()
            check(kept_t1 == 4 and all(torch.equal(a, b) for a, b in zip(arms[True], arms[False]))
                  and torch.equal(arms[False][0], eager[0]) and torch.equal(arms[False][1], eager[1]),
                  f"c. VAE zero-cache 1-frame convs on the pinned 1-tap table (pin on, {kept_t1}/4 kept) == main's "
                  f"3-tap conv (off): 1-frame and 21-frame encodes (fold on), first sight and planned path")
            del arms
            # the CUDA graphs captured with the fold on (as served) replay main's eager bits
            _cz.apply({"PRAXIS_VAE_ENC_GRAPH": (1, 21)})
            reps = _vf.build_encode_graphs(vae, (1, 21))
            got = [vae_encode_fused(vae, f) for f in fs] + [vae_encode_fused(vae, f) for f in fs]
        finally:
            _cz.apply({"PRAXIS_VAE_ENC_GRAPH": prev, "PRAXIS_VAE_ENC_FOLD": prev_fold})
        check(len(reps) == 2 and all(r["kept"] for r in reps) and torch.equal(eager[0], ref1)
              and all(torch.equal(a, eager[i % 2]) for i, a in enumerate(got)),
              f"c. VAE encode CUDA graphs (1 and 21 frames, 224x832; fold on) == eager fused path (fold off), "
              f"interleaved replays: "
              f"{[(r['shape'][2], r['kept'], round(r.get('pool_bytes', 0) / 2**20)) for r in reps]}")
        del eager, got
        # ideas 193 / 228 (PRAXIS_VAE_DEC_SUBPASS): up block 3's resnets as 2-frame sub-passes, the head once per
        # latent on its 4 frames, at the served decode (12 latents, 224x832): keep_last 24 (uint8 and the float
        # video) and the full decode, sub-passes (guarded: first sight decides) on == off, CUTLASS conv2 on and off
        z12 = torch.cat([vae_encode_fused(vae, fs[1]), vae_encode_fused(vae, fs[1].flip(2))], 2)
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels.vae_fused import vae_decode_video_fused
        saved_sub, saved_cut, saved_rb = _vf.DEC_SUBPASS, _vf.CUTLASS_CONV, _vf.CUTLASS_RB
        sp_ok, sp_n = True, 0
        try:
            for cut in (True, False):
                _vf.CUTLASS_CONV = cut
                arms = {}
                for sub in (False, (2, 3, 0)):
                    _vf.DEC_SUBPASS = sub
                    _vf.CUTLASS_RB = bool(sub)   # idea 228's shortcut-bias fold with the sub-passes (on) / off
                    arms[bool(sub)] = [o for _ in range(2) for o in (
                        vae_decode_fused(vae, z12, keep_last=24), vae_decode_video_fused(vae, z12, keep_last=24),
                        vae_decode_fused(vae, z12))]
                sp_n += len(arms[True])
                sp_ok &= all(a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
                             and torch.equal(a, b) for a, b in zip(arms[True], arms[False]))
                del arms
        finally:
            _vf.DEC_SUBPASS, _vf.CUTLASS_CONV, _vf.CUTLASS_RB = saved_sub, saved_cut, saved_rb
        rep = _vf.subpass_report()
        rbp = _vf.cutlass_rb_report(vae.model)
        check(sp_ok and sp_n == 12 and len(rep) >= 2 and all(r["kept"] for r in rep)
              and any(v[0] for v in rbp.values()),
              f"c. VAE decoder up3 2-frame sub-passes, head per latent, + conv2 shortcut-bias fold (on) == main's "
              f"schedule (off): 12-latent decode keep_last 24 (uint8, float video) and full, CUTLASS conv2 on and "
              f"off, twice each: {[(r['keep_last'], r['head_whole'], r['kept'], r['error']) for r in rep]}; rb plans "
              f"(kept, refused) {rbp}")
        del z12, fs
    print(f"   components {time.monotonic() - t0:.1f} s", flush=True)


class _Model:
    """The Praxis-1 pipeline's model pieces, built as Praxis1Pipeline builds them, without the VisualGen
    loader: the DiT (weights through checkpoint.to_model_state), the text tower and the VAE next to the
    checkpoint (``Qwen3.5-2B``, ``Wan2.2-TI2V-5B-Diffusers/vae``)."""

    def __init__(self, ckpt: Path, device) -> None:
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import (
            LazyWeights, read_praxis_config, to_model_state)
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.text_encoder import PraxisTextEncoder
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import PraxisTransformer
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.vae import PraxisVae
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import PraxisPolicy
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
            PolicyLayout, praxis_settings)
        config = read_praxis_config(ckpt)
        self.settings, self.layout, self.device = praxis_settings(config), PolicyLayout.from_config(config), device
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                transformer = PraxisTransformer(PraxisArchConfig.from_model_config(config["model_config"]))
        finally:
            torch.set_default_dtype(prev)
        transformer = transformer.to_empty(device=device)
        targets = transformer.state_dict()
        for key, value in to_model_state(LazyWeights(ckpt), device):
            targets[key].copy_(value)
        transformer.eval()
        transformer.post_load_weights()
        self.transformer = transformer
        parent = Path(ckpt).resolve().parent
        self.text_encoder = text = PraxisTextEncoder.from_pretrained(parent / "Qwen3.5-2B", device=device)
        self.vae = vae = PraxisVae.from_pretrained(parent / "Wan2.2-TI2V-5B-Diffusers" / "vae", device=device)
        self.policy = PraxisPolicy(
            layout=self.layout,
            encode_video=lambda frames: ops.call("praxis.vae_encode", vae, frames),
            encode_text=lambda prompt: ops.call("praxis.text_encode", text, prompt),
            velocity=serving.make_velocity(transformer),
            device=device,
            decode_video=lambda latent, keep_last=None: ops.call("praxis.vae_decode", vae, latent,
                                                                 keep_last=keep_last))

    def _new_episode(self, seed: int):
        return self.policy.episode(seed=seed, max_context_chunks=self.settings.max_context_chunks,
                                   exec_horizon=self.settings.chunk_size)

    def warmup(self) -> None:
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import sampler_settings
        rig = rig_yam if self.settings.embodiment == "bimanual" else rig_droid
        serving.warmup(transformer=self.transformer, vae=self.vae,
                       episode_factory=lambda: self._new_episode(self.settings.seed), rig=rig,
                       sampler=sampler_settings(self.settings), device=self.device)


def case_checkpoint(ckpt: Path, device) -> None:
    if not (ckpt / "config.json").is_file() or not list(ckpt.glob("*.safetensors")):
        print(f"SKIP d. checkpoint: {ckpt} has no config.json / weights")
        return
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import sampler_settings
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings
    prof = serving.configure(device)   # as the pipeline does: the served ops and the GPU's tuning profile
    t0 = time.monotonic()
    model = _Model(ckpt, device)
    print(f"   {prof}; load {time.monotonic() - t0:.1f} s", flush=True)
    packed = model.transformer.backbone.decoder.core.modulators_packed
    check(packed is not None and packed[0].shape[0] == 2 * model.transformer.config.dim * len(
        model.transformer.backbone.decoder.core.blocks),
          f"d. attach derived the packed decoder modulators "
          f"({None if packed is None else tuple(packed[0].shape)}, "
          f"{0 if packed is None else sum(t.numel() * t.element_size() for t in packed) / 2**20:.0f} MiB)")
    select_all("serving")
    t0 = time.monotonic()
    model.warmup()
    torch.cuda.synchronize()
    print(f"   warmup {time.monotonic() - t0:.1f} s", flush=True)
    rig = rig_yam if model.settings.embodiment == "bimanual" else rig_droid
    calls = [rig.warmup_obs(step=0, stack=1), rig.warmup_obs(step=1, stack=25)]

    def episode_actions():
        ep = model._new_episode(7)
        out = []
        for obs in calls:
            r = ep.step(obs, sampler_settings(model.settings))
            out.append((torch.tensor(r.rows), r.commands))
        return out

    serving = episode_actions()
    check(all(np.isfinite(a.numpy()).all() for a, _ in serving), "d. actions are finite")
    check(len(serving[0][1]) > 0 and len(serving[1][1]) == model.settings.chunk_size,
          f"d. first call {len(serving[0][1])} commands, later call {len(serving[1][1])} (chunk {model.settings.chunk_size})")
    again = episode_actions()
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, again)), "d. same seed -> same actions (serving ops)")
    saved_rb = settings.snapshot()
    try:
        flip = not bool(settings.PRAXIS_DECODER_ROW_BATCH)
        settings.apply({"PRAXIS_DECODER_ROW_BATCH": flip})
        flipped = episode_actions()
    finally:
        settings.apply(saved_rb)
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, flipped)),
          f"d. PRAXIS_DECODER_ROW_BATCH {not flip} == {flip}: same actions bitwise (serving ops)")
    # PRAXIS_LT_PINNED (the dense GEMMs' pinned cuBLASLt algorithms, tuned in warmup) on == off
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import dense_linear as dl
    print(f"   dense_linear pins after warmup: {sum(1 for v in dl._PINS.values() if v)} of {len(dl._PINS)} shapes",
          flush=True)
    saved_lt = settings.snapshot()
    try:
        flip = not bool(settings.PRAXIS_LT_PINNED)
        settings.apply({"PRAXIS_LT_PINNED": flip})
        flipped = episode_actions()
    finally:
        settings.apply(saved_lt)
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, flipped)),
          f"d. PRAXIS_LT_PINNED {not flip} == {flip}: same actions bitwise (serving ops)")
    saved_lr = settings.snapshot()
    try:
        flip = not bool(settings.PRAXIS_ENCODER_LIVE_ROWS)
        settings.apply({"PRAXIS_ENCODER_LIVE_ROWS": flip})
        flipped = episode_actions()
    finally:
        settings.apply(saved_lr)
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, flipped)),
          f"d. PRAXIS_ENCODER_LIVE_ROWS (idea 148) {not flip} == {flip}: same actions bitwise (serving ops)"
)
    saved_lb = settings.snapshot()
    try:
        flip = not bool(settings.PRAXIS_ENCODER_LAST_BLOCK_LIVE)
        settings.apply({"PRAXIS_ENCODER_LAST_BLOCK_LIVE": flip})
        flipped = episode_actions()
    finally:
        settings.apply(saved_lb)
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, flipped)),
          f"d. PRAXIS_ENCODER_LAST_BLOCK_LIVE (idea 212) {not flip} == {flip}: same actions bitwise (serving ops)")
    # the exact fused ops (bitwise equal to their references) leave the served actions bitwise unchanged
    exact_ops = ("praxis.qk_rope_norm", "praxis.attn_gate_merge", "praxis.dense_swiglu", "praxis.decoder_mod_rows",
                 "praxis.dense_linear", "praxis.dense_matmul")
    ops.select({n: "reference" for n in exact_ops})
    unfused = episode_actions()
    check(all(torch.equal(a, b) for (a, _), (b, _) in zip(serving, unfused)),
          "d. serving ops == serving ops with qk_rope_norm / attn_gate_merge / dense_swiglu / decoder_mod_rows / "
          "dense_linear / dense_matmul on their references (bitwise)")
    select_all(None)
    ref = episode_actions()
    for i, ((a, _), (b, _)) in enumerate(zip(serving, ref)):
        d = ops.compare(a, b)
        if i == 0:
            # coach note 73: the cold first call amplifies rounding through video guidance 4.0 (the
            # starting source fails this bar intermittently; a second noise seed moves it 0.06), so the
            # call-0 line is information; ops are judged at the op level, the policy by DROID accuracy
            print(f"INFO d. call {i} action rows: serving ops vs reference ({d}; cos > 0.99: {d.cosine > 0.99})",
                  flush=True)
            INFO.append(f"call0_cos={d.cosine:.6f}")
            continue
        check(d.cosine > 0.99, f"d. call {i} action rows: serving ops vs reference ({d})")
    select_all("serving")
    # timing of a later call with the serving ops (warm)
    ep = model._new_episode(7)
    ep.step(calls[0], sampler_settings(model.settings))
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.monotonic()
        ep.step(calls[1], sampler_settings(model.settings))
        torch.cuda.synchronize()
        ts.append((time.monotonic() - t0) * 1e3)
    print(f"   later call (serving ops, eager): {', '.join(f'{t:.0f}' for t in ts)} ms", flush=True)


def case_served_tables() -> None:
    """t. The live-window gate tables (layers.ROWS_SERVED_OPS: stage B / the encoder row cache;
    layers.DEAD_CONTEXT_SERVED_OPS: stage A) hold under the served selection (the recipe's settings profile +
    serving.sm120_ops()), so a served-impl change cannot silently disable a landed skip (idea 195)."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.runtime import settings as czs
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components import layers
    saved = czs.snapshot()
    try:
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis import serving
        czs.apply_profile("rtx_pro_6000")
        select_all("serving")
        for tname in ("ROWS_SERVED_OPS", "DEAD_CONTEXT_SERVED_OPS"):
            bad = layers.served_mismatches(getattr(layers, tname))
            check(not bad, f"t. {tname} holds under the served selection (mismatches: {bad})")
    finally:
        czs.apply(saved)
        select_all("serving")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("LLM_MODELS_ROOT", "/models"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--skip", default="", help="comma list of cases to skip (a,b,c,d)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("needs a GPU")
        return 2
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    skip = set(args.skip.split(","))
    print(f"GPU {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"torch {torch.__version__}", flush=True)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.kernels import launch
    launch.set_verify(True)   # every cached Triton launch asserts the JIT would launch the same kernel
    with torch.inference_mode():
        if "t" not in skip:
            case_served_tables()
        if "a" not in skip:
            case_ops(device)
        if "b" not in skip:
            case_tiny_dit(device)
        if "c" not in skip:
            case_components(Path(args.models), device)
        if "d" not in skip:
            case_checkpoint(Path(args.ckpt or Path(args.models) / "praxis-1-droid"), device)
    print("praxis check:", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    import json
    print(json.dumps({"passed": not FAILS, "failed": FAILS, "skipped": sorted(skip - {""}),
                      "compared": "serving ops vs the registry's reference ops (cases a-d)", "info": INFO}),
          flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
