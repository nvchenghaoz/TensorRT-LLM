# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The input of the grouped O-A at prefill sizes in one Triton launch: the attention output's inverse RoPE, its MXFP8
quantization (one UE8M0 scale per 32 values) and its split into the O-A groups, each group's codes contiguous and its
scales in the 128x4-swizzled layout FlashInfer's `mm_mxfp8` reads.

It replaces `mla_rope_inplace` (inverse, in place) followed, per group, by a strided copy and `trtllm::mxfp8_quantize`
(the per-group loop of `mxfp8_linear`): one read of the attention output and one write of the codes, the rotated BF16
never written back. Adapted from the DeepSeek-V4.1-Flash-1017 SM120 ModelCore's `attention/prefill_wo_quant.py`
(which quantized per 1x128 for that checkpoint's 128x128-block O-A); here the quantization is MXFP8 for the native
release's block-32 O-A, which this ModelCore keeps as stored.

Numerics, byte for byte the chain it replaces:
  * the rotation is `mla_rope_inplace`'s inverse form, `r_even = fma(c, x, -(ns * y))`, `r_odd = fma(c, y, ns * x)` with
    `ns = -sin`, rounded to BF16 (the sequence `csrc/csa2LowMWo.cu` also uses);
  * the quantization is `trtllm::mxfp8_quantize`'s: `sf = amax * rcp.approx(448)`, its UE8M0 byte rounded up from the
    exponent bits, the values times the exact reciprocal of that power of two, E4M3 round-to-nearest with saturation.
Padding rows of the scale layout (up to a multiple of 128) get byte 0, as `mxfp8_quantize` writes them.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_M = 4  # rows per program: one 512-wide head of 4 rows, [4, 16, 32] (the old 1x128 kernel's tile and warps)
_NUM_WARPS = 4
_HEAD_DIM = 512


@triton.jit
def _rcp_approx(x):
    """`rcp.approx.ftz.f32`, the reciprocal `trtllm::mxfp8_quantize` scales `amax` by."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["m", "mp", "cs_stride"])
def _inv_rope_mxfp8_kernel(
    o,
    positions,
    cos_sin,
    codes,
    scales,
    m,
    mp,
    cs_stride,
    O_STRIDE: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    KBP: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    group = tl.program_id(1)
    head = tl.program_id(2)  # the head within the group
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < m
    rows64 = rows.to(tl.int64)
    blk = tl.arange(0, 16)
    d = (
        blk[:, None] * 32 + tl.arange(0, 32)[None, :]
    )  # [16, 32]: the head's 512 channels by 32-wide block
    d3 = d[None, :, :]
    ok3 = row_ok[:, None, None]
    in_base = o + rows64[:, None, None] * O_STRIDE + group * GROUP_WIDTH + head * 512
    src = tl.load(in_base + d3, mask=ok3, other=0.0).to(tl.float32)
    is_rope = d3 >= NOPE_DIM
    rmask = ok3 & is_rope
    partner = tl.load(in_base + (d3 ^ 1), mask=rmask, other=0.0).to(tl.float32)
    pos = tl.load(positions + rows, mask=row_ok, other=0).to(tl.int64)
    ci = tl.maximum((d3 - NOPE_DIM) >> 1, 0)
    cbase = cos_sin + pos[:, None, None] * cs_stride
    c = tl.load(cbase + ci, mask=rmask, other=1.0)
    s = tl.load(cbase + HALF_ROPE + ci, mask=rmask, other=0.0)
    # mla_rope_inplace (interleaved pairs, inverse): x' = c * x - ns * y, y' = c * y + ns * x with ns = -sin
    ns = -s
    r_even = tl.fma(c, src, -(ns * partner))
    r_odd = tl.fma(c, src, ns * partner)
    rot = tl.where((d3 & 1) == 0, r_even, r_odd).to(tl.bfloat16).to(tl.float32)
    v = tl.where(is_rope, rot, src)
    # trtllm::mxfp8_quantize: UE8M0 of amax * rcp(448) rounded up, values times its exact reciprocal
    amax = tl.max(tl.abs(v), axis=2)  # [BLOCK_M, 16]
    sf = amax * _rcp_approx(tl.full(amax.shape, 448.0, tl.float32))
    bits = sf.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(e, 254)
    # 2 ** (127 - e) from its exponent bits (e <= 247 for any bf16 amax); e == 0 (amax 0) scales by 1 (values are 0)
    inv = ((254 - tl.minimum(e, 253)) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(e == 0, 1.0, inv)
    q = tl.minimum(tl.maximum(v * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv)
    out = (
        codes
        + group.to(tl.int64) * m * GROUP_WIDTH
        + rows64[:, None, None] * GROUP_WIDTH
        + head * 512
    )
    tl.store(out + d3, q, mask=ok3)
    # the 128x4-swizzled scale entry of (row, 32-block kb) of this group's [m, GROUP_WIDTH / 32] scales
    kb = head * 16 + blk
    r2 = rows64[:, None]
    so = (
        (r2 // 128) * (KBP * 128)
        + (kb[None, :] // 4) * 512
        + (r2 % 32) * 16
        + ((r2 % 128) // 32) * 4
        + kb[None, :] % 4
    )
    sbase = scales + group.to(tl.int64) * mp * KBP
    tl.store(sbase + so, e.to(tl.uint8), mask=(rows < mp)[:, None])


def inv_rope_mxfp8_grouped(
    o: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, groups: int, rope_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`o` bf16 `[M, heads * 512]` (not modified) -> `(codes E4M3 [G, M, W], scales uint8 [G, pad128(M) * W / 32])` with
    `W = heads * 512 / G`: group `g`'s codes `codes[g]` and its 128x4-swizzled scales `scales[g]` are what
    `trtllm::mxfp8_quantize(rope^-1(o)[:, g*W:(g+1)*W].contiguous(), True)` returns."""
    m, width = o.shape
    gw = width // groups
    heads_per_group = gw // _HEAD_DIM
    kbp = -(-(gw // 32) // 4) * 4
    mp = -(-m // 128) * 128
    codes = torch.empty((groups, m, gw), dtype=torch.float8_e4m3fn, device=o.device)
    scales = torch.empty((groups, mp * kbp), dtype=torch.uint8, device=o.device)
    if m:
        _inv_rope_mxfp8_kernel[(triton.cdiv(mp, _BLOCK_M), groups, heads_per_group)](
            o,
            positions,
            cos_sin,
            codes,
            scales,
            m,
            mp,
            cos_sin.stride(0),
            O_STRIDE=o.stride(0),
            GROUP_WIDTH=gw,
            NOPE_DIM=_HEAD_DIM - rope_dim,
            HALF_ROPE=rope_dim // 2,
            KBP=kbp,
            BLOCK_M=_BLOCK_M,
            num_warps=_NUM_WARPS,
        )
    return codes, scales
