# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/linear (dense FP8 linears at M 9..128, ported from cz-inference-engine) against PyTorch references.

Mirrors the engine's tests/deepseek_v41/check_ops.py checks for these kernels:
  * activation codes / UE8M0 scales bitwise DeepSeek's act_quant (plain and swizzled layouts);
  * split-K linears: rel_l2 <= 1e-3 vs the exact-product reference (class 'reordered'), repeat bitwise, the folded
    reduce bitwise the two-launch path, counters back at 0;
  * fused epilogues (reduce + rmsnorm / swiglu / widen, rmsnorm / swiglu + FP8 swizzled quant): bitwise the unfused
    chain;
  * FlashInfer arms (when available): rel_l2, repeat bitwise; CUDA-graph replays bitwise their eager twins.
  * the attention's 9..128-row projections (api.AttnInputProjections / AttnOutputProjection / linear_bf16_decode)
    against the path they replace on SM120 (mxfp8_quantize + trtllm::flashinfer_mm_mxfp8 for the MXFP8 Linears,
    mla_rope_inplace + the 1x128 FP8 block-scaling BMM for O-A, cuBLAS for the index head weights) and against
    the exact-product reference; captured replays bitwise eager.
Shapes are one TP4 rank's (RTX PRO 6000 target): wq_a 1280x5120, wkv 512x5120, wq_b 8192x1280, index_wq_b
4096x1280, wo_a 2 x 1024x4096, o_b_proj 5120x2048, index weights_proj 32x5120, shared gate/up 1152x5120 and down
5120x1152.
"""

import importlib

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.linear"  # noqa: E501
REL_L2_MAX = 1e-3  # accumulation order only; an occasional BF16 output rounding flip


def _mod(name):
    return importlib.import_module(f"{_PKG}.{name}")


_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the ported kernels (tl.dot_scaled mxf8f6f4, griddepcontrol) target SM120",
)

# ---- references ---------------------------------------------------------------------------------------------------


def _ref_quant(x: torch.Tensor):
    """DeepSeek act_quant per 1x32 block: (E4M3 codes [M, K], biased UE8M0 exponents uint8 [M, K/32])."""
    m, k = x.shape
    xf = x.float().view(m, k // 32, 32)
    amax = xf.abs().amax(-1).clamp_min(1e-4)
    v = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    bits = v.view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = (e << 23).view(torch.float32)
    q = (xf / s[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(m, k), e.to(torch.uint8)


def _dequant_act(q, e):
    m, k = q.shape
    return (q.float().view(m, k // 32, 32) * torch.exp2(e.float() - 127)[..., None]).view(m, k)


def _dequant_w(w, s32):
    s = torch.exp2(s32.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return w.float() * s


def _ref_linear(x, w, s32):
    q, e = _ref_quant(x)  # FP64 sum of the exact products (no TF32), one BF16 rounding
    return (_dequant_act(q, e).double() @ _dequant_w(w, s32).double().t()).to(torch.bfloat16)


def _rel_l2(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _weight(n, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 64).clamp(-448, 448).to(torch.float8_e4m3fn).to(dev)
    s32 = (
        torch.randint(118, 124, (n // 32, k // 32), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .to(dev)
    )
    return w, s32


def _act(m, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, k, generator=g) * torch.rand(m, 1, generator=g) * 3
    return x.to(torch.bfloat16).to(dev)


# ---- weight-scale helpers (CPU) -----------------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", [(1792, 5120), (1152, 5120), (5120, 1152), (96, 64)])
def test_swizzle_roundtrip(n, k):
    w = _mod("weights")
    raw = torch.randint(100, 140, (n // 32, k // 32), dtype=torch.int32).to(torch.uint8)
    swz = w.swizzled_from_raw32(raw, n)
    assert swz.numel() == w.swizzled_numel(n, k // 32)
    assert torch.equal(w.raw32_from_swizzled(swz, n, k), raw)
    # a row-concatenation at a 128-row boundary is the concatenation of the swizzled buffers (concat_mxfp8_linears)
    if n % 256 == 0:
        top = w.swizzled_from_raw32(raw[: n // 64], n // 2)
        bot = w.swizzled_from_raw32(raw[n // 64 :], n // 2)
        assert torch.equal(torch.cat([top, bot]), swz)
    bad = swz.clone()
    bad[w.swizzle_offsets(torch.tensor([1]), k // 32)[0, 0]] ^= (
        1  # row 1 differs from row 0 of its block
    )
    with pytest.raises(ValueError):
        w.raw32_from_swizzled(bad, n, k)


def test_raw32_from_block128_describes_the_same_weight():
    w = _mod("weights")
    n, k = 1152, 5120
    table = torch.exp2(torch.randint(-12, 4, ((n + 127) // 128, (k + 127) // 128)).float())
    raw = w.raw32_from_block128(table, n, k)
    s128 = table.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    s32 = torch.exp2(raw.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.equal(s128, s32)
    with pytest.raises(ValueError):
        w.raw32_from_block128(table * 1.5, n, k)  # not powers of two


def test_wo_a_weight_expands_ue8m0_blocks():
    w = _mod("weights")
    g, r, din = 2, 256, 512
    o_a = torch.zeros(g, r, din, dtype=torch.float8_e4m3fn)
    exps = torch.randint(110, 140, (g, r // 128, din // 128), dtype=torch.int32).to(torch.uint8)
    lin = w.wo_a_weight(o_a, exps)
    assert lin.weight.shape == (g * r, din) and lin.weight.data_ptr() == o_a.data_ptr()
    table = torch.exp2(exps.float() - 127).reshape(g * r // 128, din // 128)
    assert torch.equal(lin.scale32, w.raw32_from_block128(table, g * r, din))
    with pytest.raises(ValueError):
        w.wo_a_weight(o_a, exps[:, :1])


@_needs_sm120
@pytest.mark.parametrize("m", [9, 33, 128])
def test_swizzle_matches_trtllm_block_scale_interleave(m):
    w = _mod("weights")
    raw = torch.randint(100, 140, (m, 160), dtype=torch.int32).to(torch.uint8).cuda()
    ref = torch.ops.trtllm.block_scale_interleave(raw).reshape(-1)
    rows = torch.arange(m, device="cuda")
    mine = torch.zeros(w.swizzled_numel(m, 160), dtype=torch.uint8, device="cuda")
    mine[w.swizzle_offsets(rows, 160).reshape(-1)] = raw.reshape(-1)
    assert torch.equal(ref.view(torch.uint8)[: mine.numel()], mine)


# ---- activation quantization --------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [9, 32, 128])
def test_quant_act_bitwise_reference(m):
    qm, w = _mod("quant"), _mod("weights")
    x = _act(m, 5120, "cuda", m)
    x[0, :32] = 0.0  # an all-zero block (amax clamp)
    x[1, 32:64] = 1e-6  # a block below the clamp
    q, e = qm.quant_act(x)
    rq, re = _ref_quant(x)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(e, re)
    qs, es = qm.quant_act(x, swizzle=True)
    assert torch.equal(qs.view(torch.uint8), rq.view(torch.uint8))
    rows = torch.arange(m, device="cuda")
    want = torch.zeros(w.swizzled_numel(m, 160), dtype=torch.uint8, device="cuda")
    want[w.swizzle_offsets(rows, 160).reshape(-1)] = re.reshape(-1)
    assert torch.equal(es, want)


# ---- split-K FP8 linear -------------------------------------------------------------------------------------------

_SHAPES = [
    (1280, 5120),
    (512, 5120),
    (8192, 1280),
    (4096, 1280),
    (5120, 2048),
    (1152, 5120),
    (5120, 1152),
]


@_needs_sm120
@pytest.mark.parametrize("n,k", _SHAPES)
@pytest.mark.parametrize("m", [9, 16, 17, 32])
def test_linear_fp8_smallm(n, k, m):
    lsm = _mod("linear_fp8_smallm")
    w, s32 = _weight(n, k, "cuda", n + k)
    x = _act(m, k, "cuda", m)
    qd = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda")
    ed = torch.empty(m, k // 32, dtype=torch.uint8, device="cuda")
    y = lsm.linear_fp8_smallm(x, w, s32, debug=(qd, ed))
    again = lsm.linear_fp8_smallm(x, w, s32)
    assert _rel_l2(y, _ref_linear(x, w, s32)) <= REL_L2_MAX
    assert torch.equal(y, again)
    rq, re = _ref_quant(x)
    assert torch.equal(qd.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(ed, re)
    lsm.FOLD = False
    try:
        two = lsm.linear_fp8_smallm(x, w, s32)
    finally:
        lsm.FOLD = True
    assert torch.equal(y, two)
    assert lsm.counters_all_zero()


# ---- fused epilogues: bitwise the unfused chain -------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [9, 16, 17, 32])
def test_reduce_epilogues_bitwise_unfused_chain(m):
    lsm, epi, el = _mod("linear_fp8_smallm"), _mod("linear_epi"), _mod("elementwise")
    w, s32 = _weight(1280, 5120, "cuda", 1)
    x = _act(m, 5120, "cuda", m)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    lin = lsm.linear_fp8_smallm(x, w, s32)
    assert torch.equal(
        epi.linear_fp8_rmsnorm(x, w, s32, norm_w, 1e-20), el.rmsnorm(lin, norm_w, 1e-20)
    )
    assert torch.equal(epi.linear_fp8_widen(x, w, s32), lin.float())
    w1, s1 = _weight(1152, 5120, "cuda", 2)
    w3, s3 = _weight(1152, 5120, "cuda", 3)
    for limit in (None, 10.0):
        h = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, limit)
        ref = el.swiglu(lsm.linear_fp8_smallm(x, w1, s1), lsm.linear_fp8_smallm(x, w3, s3), limit)
        assert torch.equal(h, ref)
    assert lsm.counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("m", [33, 128])
def test_fp8_swizzled_epilogues_bitwise(m):
    qm, el = _mod("quant"), _mod("elementwise")
    a = _act(m, 1280, "cuda", m)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    y, q, e = el.rmsnorm_fp8_swz(a, norm_w, 1e-20)
    y_ref = el.rmsnorm(a, norm_w, 1e-20)
    q_ref, e_ref = qm.quant_act(y_ref, swizzle=True)
    assert (
        torch.equal(y, y_ref)
        and torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        and torch.equal(e, e_ref)
    )
    g, u = _act(m, 1152, "cuda", 5), _act(m, 1152, "cuda", 6)
    hq, hs = el.swiglu_fp8_swz(g, u, 10.0)
    rq, rs = qm.quant_act(el.swiglu(g, u, 10.0), swizzle=True)
    assert torch.equal(hq.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(hs, rs)


# ---- FlashInfer arms (32 < M <= 128) ------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize(
    "n,k", [(1280, 5120), (8192, 1280), (4096, 1280), (5120, 2048), (1152, 5120)]
)
@pytest.mark.parametrize("m", [33, 128])
def test_mm_arms(n, k, m):
    pytest.importorskip("flashinfer")
    arms, qm, w_mod = _mod("mm_arms"), _mod("quant"), _mod("weights")
    w, s32 = _weight(n, k, "cuda", n * 3 + k)
    swz = w_mod.swizzled_from_raw32(s32, n)
    x = _act(m, k, "cuda", m)
    xq, xs = qm.quant_act(x, swizzle=True)
    y = arms.mm(xq, xs, w, swz)
    if y is None:
        pytest.skip(f"no FlashInfer arm runs here for {arms.arm_for(m, n, k)!r}")
    assert _rel_l2(y, _ref_linear(x, w, s32)) <= REL_L2_MAX
    assert torch.equal(y, arms.mm(xq, xs, w, swz))


# ---- CUDA graphs --------------------------------------------------------------------------------------------------


@_needs_sm120
@pytest.mark.parametrize("m", [16, 32])
def test_graph_replay_bitwise_eager(m):
    lsm, epi = _mod("linear_fp8_smallm"), _mod("linear_epi")
    w, s32 = _weight(1280, 5120, "cuda", 11)
    wb, sb = _weight(8192, 1280, "cuda", 12)
    norm_w = (torch.rand(1280, device="cuda") + 0.5).to(torch.bfloat16)
    x = _act(m, 5120, "cuda", 0)

    def chain():
        qr = epi.linear_fp8_rmsnorm(x, w, s32, norm_w, 1e-20)
        return qr, lsm.linear_fp8_smallm(qr, wb, sb)

    eager = chain()  # compiles and allocates the counter pool outside the capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        chain()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(graph, stream=stream):
            outs = chain()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(outs, eager))
    assert lsm.counters_all_zero()


# ---- czie landing 439: the BM = 32 split-K fold at FOLD_LIN32 (shared-expert w1 / w3 rank slice) ------------------


@_needs_sm120
@pytest.mark.parametrize("m", [17, 32])
def test_stageb_fold_bitwise_two_launch(m):
    lsm, epi, el = _mod("linear_fp8_smallm"), _mod("linear_epi"), _mod("elementwise")
    n, k = 576, 5120
    assert (
        lsm.fold_bm_ok(32, n, k)
        and not lsm.fold_bm_ok(32, 1280, 5120)
        and lsm.fold_bm_ok(16, 1280, 5120)
    )
    w1, s1 = _weight(n, k, "cuda", 21)
    w3, s3 = _weight(n, k, "cuda", 22)
    x = _act(m, k, "cuda", m)
    y = lsm.linear_fp8_smallm(x, w1, s1)  # folded (BM 32, split > 1)
    h = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, 10.0)  # one dual launch
    lsm.STAGEB = False
    try:
        y2 = lsm.linear_fp8_smallm(x, w1, s1)  # GEMM + _splitk_reduce_kernel
        h2 = epi.linear_fp8_swiglu(x, w1, s1, w3, s3, 10.0)  # 2 GEMMs + reduce_swiglu
    finally:
        lsm.STAGEB = True
    assert torch.equal(y, y2) and torch.equal(h, h2)
    assert torch.equal(h, el.swiglu(y2, lsm.linear_fp8_smallm(x, w3, s3), 10.0))
    assert lsm.counters_all_zero()


# ---- mm_arms: FlashInfer's tuning pass leaves a signature unresolved -----------------------------------------------


@_needs_sm120
def test_mm_arms_resolve_after_flashinfer_tuning():
    flashinfer = pytest.importorskip("flashinfer")
    arms, qm, w_mod = _mod("mm_arms"), _mod("quant"), _mod("weights")
    m, n, k = 34, 1280, 5120  # a row count no other test resolves
    w, s32 = _weight(n, k, "cuda", 51)
    swz = w_mod.swizzled_from_raw32(s32, n)
    xq, xs = qm.quant_act(_act(m, k, "cuda", 52), swizzle=True)
    with flashinfer.autotune():
        assert arms.mm(xq, xs, w, swz) is None
    if arms.mm(xq, xs, w, swz) is None:
        pytest.skip(f"no FlashInfer arm runs here for {arms.arm_for(m, n, k)!r}")
    assert arms.resolved(m, n, k)


# ---- CSA2 attention projections at 9..128 rows (api) ---------------------------------------------------------------

_Q_RANK, _HIDDEN, _GROUPS, _RANK, _DEPTH, _HEADS, _HEAD_DIM, _ROPE = (
    1280,
    5120,
    2,
    1024,
    4096,
    16,
    512,
    64,
)


def _current_mxfp8_linear(a, w, swz):
    """The MXFP8 Linear's SM120 forward: mxfp8_quantize, then FlashInfer's CUTLASS MXFP8 GEMM."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers trtllm::flashinfer_mm_mxfp8)

    if not hasattr(torch.ops.trtllm, "flashinfer_mm_mxfp8"):
        pytest.skip("trtllm::flashinfer_mm_mxfp8 is not registered (no FlashInfer mm_mxfp8)")
    aq, asf = torch.ops.trtllm.mxfp8_quantize(a.contiguous(), True)
    return torch.ops.trtllm.flashinfer_mm_mxfp8(aq, asf, w, swz, torch.bfloat16)


def _input_projections():
    api, w_mod = _mod("api"), _mod("weights")
    fused, fused_s = _weight(_Q_RANK + 512, _HIDDEN, "cuda", 31)
    wq_b, wq_b_s = _weight(8192, _Q_RANK, "cuda", 32)
    idx, idx_s = _weight(4096, _Q_RANK, "cuda", 33)
    norm_w = (torch.rand(_Q_RANK, generator=torch.Generator().manual_seed(34)) + 0.5).to(
        torch.bfloat16
    )
    raw = {"fused": (fused, fused_s), "wq_b": (wq_b, wq_b_s), "idx": (idx, idx_s)}
    swz = {key: w_mod.swizzled_from_raw32(s, w.shape[0]) for key, (w, s) in raw.items()}
    proj = api.AttnInputProjections(
        fused,
        swz["fused"],
        _Q_RANK,
        wq_b,
        swz["wq_b"],
        norm_w.cuda(),
        1e-20,
        idx,
        swz["idx"],
    )
    return proj, raw, swz, norm_w.cuda()


def _rope_table(positions=4096):
    angles = torch.arange(positions, device="cuda").float()[:, None] * torch.exp2(
        -torch.arange(_ROPE // 2, device="cuda").float() / 4
    )
    return torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()


def _output_projection():
    from tensorrt_llm.quantization.utils import fp8_utils

    api, w_mod = _mod("api"), _mod("weights")
    g = torch.Generator(device="cpu").manual_seed(41)
    o_a = (torch.randn(_GROUPS, _RANK, _DEPTH, generator=g) * 64).clamp(-448, 448)
    o_a = o_a.to(torch.float8_e4m3fn).cuda()
    exps = torch.randint(118, 124, (_GROUPS, _RANK // 128, _DEPTH // 128), generator=g)
    packed = fp8_utils.transform_sf_into_required_layout(
        torch.exp2(exps.float() - 127).cuda(),
        mn=_RANK,
        k=_DEPTH,
        recipe=(1, 128, 128),
        num_groups=_GROUPS,
        is_sfa=False,
    )
    o_b, o_b_s = _weight(_HIDDEN, _GROUPS * _RANK, "cuda", 42)
    o_b_swz = w_mod.swizzled_from_raw32(o_b_s, _HIDDEN)
    cos_sin = _rope_table()
    proj = api.AttnOutputProjection(
        o_a, exps.to(torch.uint8).cuda(), cos_sin, _HEADS, _HEAD_DIM, _ROPE, o_b, o_b_swz
    )
    return proj, o_a, exps.cuda(), packed, (o_b, o_b_s, o_b_swz), cos_sin


@_needs_sm120
@pytest.mark.parametrize("m", [9, 16, 32, 64, 128])
def test_attention_inputs_match_current_path(m):
    qm = _mod("quant")
    proj, raw, swz, norm_w = _input_projections()
    x = _act(m, _HIDDEN, "cuda", m)
    qr, q, swa, index_q = proj(x, True)
    assert proj(x, False)[3] is None

    # Same activation codes as the Linears' mxfp8_quantize (no block of x has amax < 1e-4).
    codes, _ = qm.quant_act(x, swizzle=True)
    ref_codes, _ = torch.ops.trtllm.mxfp8_quantize(x, True)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))

    # Q-A || KV: the current fused GEMM and the exact-product reference.
    fused, fused_s = raw["fused"]
    combined = _current_mxfp8_linear(x, fused, swz["fused"])
    assert _rel_l2(swa, combined[:, _Q_RANK:]) <= REL_L2_MAX
    assert _rel_l2(swa, _ref_linear(x, fused[_Q_RANK:], fused_s[_Q_RANK // 32 :])) <= REL_L2_MAX
    latent = combined[:, :_Q_RANK].float()
    qr_ref = latent * torch.rsqrt(latent.pow(2).mean(-1, keepdim=True) + 1e-20) * norm_w.float()
    assert _rel_l2(qr, qr_ref.to(torch.bfloat16)) <= 1e-2  # through the latent's BF16 rounding

    # Q-B and index-Q on this qr: the current Linears and the exact-product reference.
    for out, key in ((q, "wq_b"), (index_q, "idx")):
        w, s = raw[key]
        assert out.shape == (m, w.shape[0]) and out.is_contiguous()
        assert _rel_l2(out, _current_mxfp8_linear(qr, w, swz[key])) <= REL_L2_MAX
        assert _rel_l2(out, _ref_linear(qr, w, s)) <= REL_L2_MAX
    again = proj(x, True)
    assert all(torch.equal(a, b) for a, b in zip((qr, q, swa, index_q), again))
    assert _mod("linear_fp8_smallm").counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("m", [9, 16, 32, 64, 128])
def test_attention_output_matches_current_path(m):
    from tensorrt_llm._torch.attention.mla import fp8_block_scaling_bmm_out

    proj, o_a, exps, packed, (o_b, o_b_s, o_b_swz), cos_sin = _output_projection()
    g = torch.Generator(device="cpu").manual_seed(m)
    output = (torch.randn(m, _HEADS * _HEAD_DIM, generator=g) * 2).to(torch.bfloat16).cuda()
    positions = torch.randint(0, cos_sin.shape[0], (m,), generator=g).int().cuda()
    rotated = output.clone()
    assert proj.accepts(output, positions)
    latent = proj.o_lora(output, positions)
    projected = proj.o_b(latent)

    # The current path: the same in-place inverse RoPE, the 1x128 FP8 block-scaling BMM, the O-B Linear.
    torch.ops.trtllm.mla_rope_inplace(
        rotated.view(m, _HEADS, _HEAD_DIM),
        positions,
        cos_sin,
        _HEADS,
        _HEAD_DIM - _ROPE,
        _ROPE,
        True,
        False,
    )
    assert torch.equal(output, rotated)
    current = torch.empty(m, _GROUPS, _RANK, dtype=torch.bfloat16, device="cuda")
    fp8_block_scaling_bmm_out(
        rotated.view(m, _GROUPS, _DEPTH), o_a, packed, current.transpose(0, 1)
    )
    current = current.view(m, _GROUPS * _RANK)

    # O-A: exact against its own 1x32 quantization; one quantization step of o like the current
    # path's, on finer blocks, so no larger error against the unquantized product.
    w = o_a.float() * torch.exp2(exps.float() - 127).repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    q, e = _ref_quant(rotated)
    act = _dequant_act(q, e).view(m, _GROUPS, _DEPTH).double()
    exact = torch.einsum("mgk,grk->mgr", act, w.double()).reshape(m, -1).to(torch.bfloat16)
    assert _rel_l2(latent, exact) <= REL_L2_MAX
    unquantized = torch.einsum(
        "mgk,grk->mgr", rotated.view(m, _GROUPS, _DEPTH).double(), w.double()
    ).reshape(m, -1)
    assert _rel_l2(latent, unquantized) <= 1.05 * _rel_l2(current, unquantized)
    assert _rel_l2(latent, current) <= 5e-2

    # O-B on this latent: the current Linear and the exact-product reference.
    assert projected.shape == (m, _HIDDEN)
    assert _rel_l2(projected, _current_mxfp8_linear(latent, o_b, o_b_swz)) <= REL_L2_MAX
    assert _rel_l2(projected, _ref_linear(latent, o_b, o_b_s)) <= REL_L2_MAX
    assert _mod("linear_fp8_smallm").counters_all_zero()


@_needs_sm120
@pytest.mark.parametrize("m", [9, 16])
def test_index_weights_bf16_decode(m):
    api = _mod("api")
    g = torch.Generator(device="cpu").manual_seed(m)
    x = torch.randn(m, _HIDDEN, generator=g).to(torch.bfloat16).cuda()
    w = (torch.randn(32, _HIDDEN, generator=g) / 64).to(torch.bfloat16).cuda()
    y = api.linear_bf16_decode(x, w)
    assert y is not None and _rel_l2(y, torch.nn.functional.linear(x, w)) <= REL_L2_MAX
    assert api.linear_bf16_decode(x[:8], w) is None  # small_n_gemv's rows
    assert api.linear_bf16_decode(torch.cat((x, x[:8])), w) is None  # cuBLAS keeps 17+


@_needs_sm120
@pytest.mark.parametrize("m", [16, 64])
def test_attention_projections_graph_replay(m):
    inputs = _input_projections()[0]
    output_proj, *_, cos_sin = _output_projection()
    x = _act(m, _HIDDEN, "cuda", m)
    attn = (torch.randn(m, _HEADS * _HEAD_DIM, device="cuda") * 2).to(torch.bfloat16)
    positions = torch.randint(0, cos_sin.shape[0], (m,), device="cuda").int()
    buffer = attn.clone()

    def step():
        latent = output_proj.o_lora(buffer, positions)
        return (*inputs(x, True), latent, output_proj.o_b(latent))

    inputs.warmup("cuda", (m,))
    output_proj.warmup("cuda", (m,))
    eager = step()  # rotates buffer: restore it before every run
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        buffer.copy_(attn)
        step()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(graph, stream=stream):
            buffer.copy_(attn)
            outs = step()
            # a row count never run eagerly stays on the caller's path
            assert inputs(x[: m - 1], True) is None
            assert not output_proj.accepts(buffer[: m - 1], positions[: m - 1])
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(outs, eager))
    assert _mod("linear_fp8_smallm").counters_all_zero()
