"""Single-pass VAE conv input (branch 58, idea 59): the Wan RMS norm's denominator computed in-kernel in the exact
reduction order of ``torch.linalg.vector_norm(x, 2, 1, True, dtype=fp32)`` (ATen's setReduceConfig replayed per
shape and layout, ``reduce_order``), then the norm -> SiLU -> pad chain with ``vae_fused._rms_silu_pad_kernel``'s
roundings (IEEE fp32 divides, libdevice ``expf``, no FMA contraction), so the norm input is read from DRAM once.

Dtypes and rounding points (the reference: ``WanRMS_norm`` + SiLU under fp16 autocast): fp16 input; fp32
sum of squares (fma from 0, ATen's per-thread accumulator split, block tree and global reduce, all fp32), sqrt
(sqrt.rn), clamp_min(1e-12); fp32 x / d rounded to fp16; * scale in fp32 rounded to fp16; * gamma (bf16) in fp32;
+ 0.0; silu x / (1 + exp(-x)) in fp32 (div.rn); fp16 store. With ``HAS_B`` the input is a conv's raw
channels-last fp16 output and the norm input is fp16(fp32(y) + fp32(b)), exactly as ``_to_ncdhw_kernel`` forms
main's NCDHW tensor. Every caller keeps the single pass only where a first-sight check shows it bitwise equal to
main's two-kernel path.
"""
from __future__ import annotations

import torch
import triton
from torch import Tensor
import triton.language as tl
from triton.language.extra import libdevice

from ..runtime import settings as _settings

from .launch import FastKernel


@triton.jit
def _div_ieee(a, b):
    """IEEE fp32 a / b, round to nearest, no flush-to-zero (div.rn.f32)."""
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _norm_in(x_ptr, b_ptr, pix, c, sxc, mask, C, HAS_B: tl.constexpr):
    """The norm's fp16 input at channels c (rows) x pixels pix (columns) as fp32, 0 where masked; with HAS_B the
    conv's bias added first, fp32 add rounded to fp16 (as ``_to_ncdhw_kernel``)."""
    v = tl.load(x_ptr + pix + c.to(tl.int64) * sxc, mask=mask, other=0.0)
    if HAS_B:
        b = tl.load(b_ptr + c, mask=c < C, other=0.0)
        v = (v.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
        v = tl.where(mask, v, 0.0)
    return v.to(tl.float32)


@triton.jit
def _half(v, R: tl.constexpr, HALF: tl.constexpr, P: tl.constexpr):
    """[R, 2 * HALF, P] -> [R, HALF, P]: v[:, y] + v[:, y + HALF] (one step of ATen's block_y_reduce)."""
    v = tl.reshape(v, [R, 2, HALF, P])
    v = tl.permute(v, (0, 2, 3, 1))
    a, b = tl.split(v)
    return a + b


@triton.jit
def _tree(v, R: tl.constexpr, BH: tl.constexpr, P: tl.constexpr):
    """[R, BH, P] -> [R, P]: ATen's block_y_reduce over block.y = BH (offset BH/2, BH/4, ...: v[y] += v[y + off])
    for each of the R rows."""
    if BH >= 16:
        v = _half(v, R, 8, P)
    if BH >= 8:
        v = _half(v, R, 4, P)
    if BH >= 4:
        v = _half(v, R, 2, P)
    if BH >= 2:
        v = _half(v, R, 1, P)
    return tl.reshape(v, [R, P])


@triton.jit
def _seq_ctas(q, K: tl.constexpr, BH: tl.constexpr, P: tl.constexpr):
    """[K * BH, P] (block partials, row k * BH + y) -> [BH, P]: ATen's global_reduce, thread y summing blocks
    y, y + BH, ... in order, from 0 (0 + q exact): ((q[y] + q[y + BH]) + q[y + 2 BH]) + q[y + 3 BH]."""
    if K == 1:
        r = q
    elif K == 2:
        q0, q1 = tl.split(tl.permute(tl.reshape(q, [2, BH, P]), (1, 2, 0)))
        r = q0 + q1
    else:
        e0, e1 = tl.split(tl.permute(tl.reshape(q, [2, 2, BH, P]), (2, 3, 0, 1)))   # [BH, P, k1], k = 2 k1 + k0
        q0, q2 = tl.split(e0)
        q1, q3 = tl.split(e1)
        r = ((q0 + q1) + q2) + q3
    return r


@triton.jit(do_not_specialize=["C", "T", "H", "W", "sxt", "sxh", "sot", "soh", "sow", "snt", "snh", "snw",
                               "CPP"])   # (a float is never specialized: "scale" needs no entry)
def _norm_silu_pad_kernel(x_ptr, b_ptr, g_ptr, o_ptr, n_ptr, C, T, H, W, sxc, sxt, sxh, sxw, sot, soh, sow, snt, snh,
                          snw, scale, CPP, BH: tl.constexpr, CT: tl.constexpr, CTP: tl.constexpr, U: tl.constexpr,
                          BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr, HAS_B: tl.constexpr, QUAD: tl.constexpr,
                          QU: tl.constexpr, HAS_N: tl.constexpr):
    """``_rms_silu_pad_kernel`` with the norm's denominator computed in-kernel, in ATen's order for
    ``torch.linalg.vector_norm(x, 2, 1, True, dtype=fp32)`` at this shape (``reduce_order``). A program owns the
    padded row o[:, t + 2, hp, BLOCK_W tile] for channels [CPP * pid2, CPP * (pid2 + 1)), and (HAS_N) writes it
    also to the next causal cache n (n[:, :, t + 2 - T]) when t >= T - 2.

    The denominator, per pixel, over all C: ATen's reduce kernel splits C over ``CT`` blocks x ``BH`` threads;
    thread (cta, y) sums c = r + S m (r = cta BH + y, S = CT BH, m = 0, 1, ...) into accumulator m % 4 as
    fma(x, x, acc) from 0, then ((a0 + a1) + a2) + a3; block_y_reduce (a tree over y) per block; for CT > 1,
    global_reduce (thread y sums blocks y, y + BH, ... in order) and block_y_reduce again; sqrt; clamp_min(1e-12).
    Here the CT x BH threads are the rows of one [CTP * BH, BLOCK_W] tile (rows past CT * BH masked to 0, which
    add exactly), loaded U times 4 rows of m per loop trip. The chain then reruns over the program's channels
    (the tile is L1/L2-resident): the same roundings as ``_rms_silu_pad_kernel``, with IEEE divides.

    HAS_B: x is a conv's raw channels-last output and the norm's input is fp16(fp32(x) + fp32(b[c])), formed in
    registers as ``_to_ncdhw_kernel`` forms it (the block's conv1 -> conv2 hand-off, never written NCDHW)."""
    pid = tl.program_id(0)
    hp = (pid % (H + 2)).to(tl.int64)
    t = (pid // (H + 2)).to(tl.int64)
    wp = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    h = hp - 1
    w = wp - 1
    inside = (hp >= 1) & (hp <= H) & (wp >= 1) & (wp <= W)                       # [BLOCK_W]
    pix = (t * sxt + h * sxh + w.to(tl.int64) * sxw)[None, :]
    R: tl.constexpr = CTP * BH
    r = tl.arange(0, R)[:, None]
    S = CT * BH
    if QUAD:
        # channel-contiguous input (sxc 1) and CT a power of 2 (S = R): one load covers QU x 4 consecutive m
        # (channels [c00, c00 + 4 S QU), row (u, i, r) <-> m = c00 / S + 4 u + i), sliced per u in registers;
        # accumulator i takes its m in the same order
        acc = tl.zeros([4, R, BLOCK_W], tl.float32)
        j = tl.arange(0, QU * 4 * R)[:, None]
        for c00 in range(0, C, QU * 4 * R):
            c = c00 + j
            v = _norm_in(x_ptr, b_ptr, pix, c, sxc, (c < C) & inside[None, :], C, HAS_B)
            if QU == 1:
                v0 = tl.reshape(v, [4, R, BLOCK_W])
                acc = tl.fma(v0, v0, acc)
            elif QU == 2:
                v0, v1 = tl.split(tl.permute(tl.reshape(v, [2, 4, R, BLOCK_W]), (1, 2, 3, 0)))
                acc = tl.fma(v0, v0, acc)
                acc = tl.fma(v1, v1, acc)
            else:
                e0, e1 = tl.split(tl.permute(tl.reshape(v, [2, 2, 4, R, BLOCK_W]), (2, 3, 4, 0, 1)))
                v0, v2 = tl.split(e0)
                v1, v3 = tl.split(e1)
                acc = tl.fma(v0, v0, acc)
                acc = tl.fma(v1, v1, acc)
                acc = tl.fma(v2, v2, acc)
                acc = tl.fma(v3, v3, acc)
        f0, f1 = tl.split(tl.permute(tl.reshape(acc, [2, 2, R, BLOCK_W]), (2, 3, 0, 1)))   # [R, W, i1], i0 = 0/1
        a0, a2 = tl.split(f0)
        a1, a3 = tl.split(f1)
    else:
        rmask = (r < S) & inside[None, :]
        a0 = tl.zeros([R, BLOCK_W], tl.float32)
        a1 = tl.zeros([R, BLOCK_W], tl.float32)
        a2 = tl.zeros([R, BLOCK_W], tl.float32)
        a3 = tl.zeros([R, BLOCK_W], tl.float32)
        for c00 in range(0, C, 4 * S * U):
            for u in tl.static_range(U):
                c0 = c00 + u * 4 * S + r
                c1 = c0 + S
                c2 = c1 + S
                c3 = c2 + S
                v0 = _norm_in(x_ptr, b_ptr, pix, c0, sxc, rmask & (c0 < C), C, HAS_B)
                v1 = _norm_in(x_ptr, b_ptr, pix, c1, sxc, rmask & (c1 < C), C, HAS_B)
                v2 = _norm_in(x_ptr, b_ptr, pix, c2, sxc, rmask & (c2 < C), C, HAS_B)
                v3 = _norm_in(x_ptr, b_ptr, pix, c3, sxc, rmask & (c3 < C), C, HAS_B)
                a0 = tl.fma(v0, v0, a0)
                a1 = tl.fma(v1, v1, a1)
                a2 = tl.fma(v2, v2, a2)
                a3 = tl.fma(v3, v3, a3)
    q = _tree(tl.reshape(((a0 + a1) + a2) + a3, [CTP, BH, BLOCK_W]), CTP, BH, BLOCK_W)   # per block: [CTP, W]
    if CTP > 1:
        q = _seq_ctas(q, CTP // BH, BH, BLOCK_W)                                          # [BH, W]
        q = _tree(tl.reshape(q, [1, BH, BLOCK_W]), 1, BH, BLOCK_W)
    d = tl.sqrt_rn(tl.reshape(q, [BLOCK_W]))
    d = tl.where(d < 1e-12, 1e-12, d)                                           # clamp_min(1e-12), NaN kept
    d = tl.where(inside, d, 1.0)[None, :]
    st = (t + 2) * sot + hp * soh + wp.to(tl.int64)[None, :] * sow
    sn = (t + 2 - T) * snt + hp * snh + wp.to(tl.int64)[None, :] * snw
    in_next = t + 2 >= T
    cs = tl.program_id(2) * CPP
    for c0 in range(cs, tl.minimum(cs + CPP, C), BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)[:, None]
        valid = inside[None, :] & (c < C)
        x = _norm_in(x_ptr, b_ptr, pix, c, sxc, valid, C, HAS_B)
        yv = _div_ieee(x, d).to(tl.float16)                        # F.normalize in fp32, .to(fp16)
        yv = (yv.to(tl.float32) * scale).to(tl.float16)            # * scale (fp16 tensor, fp32 opmath)
        gm = tl.load(g_ptr + c, mask=c < C, other=0.0).to(tl.float32)
        z = yv.to(tl.float32) * gm                                 # fp16 * bf16 gamma -> fp32
        z = z + 0.0                                                # + bias (0.0)
        s = _div_ieee(z, 1.0 + libdevice.exp(-z))                  # silu, fp32 opmath: x / (1 + exp(-x))
        s = tl.where(valid, s, 0.0).to(tl.float16)
        smask = (wp[None, :] < W + 2) & (c < C)
        tl.store(o_ptr + c + st, s, mask=smask)
        if HAS_N:
            tl.store(n_ptr + c + sn, s, mask=smask & in_next)


@triton.jit
def _norm_silu_pad_v2_kernel(x_ptr, g_ptr, o_ptr, n_ptr, C, T, H, W, sxc, sxt, sxh, sot, soh, sow, snt, snh, snw,
                             scale, BH: tl.constexpr, CT: tl.constexpr, CTP: tl.constexpr, U: tl.constexpr,
                             BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr, HAS_N: tl.constexpr):
    """Idea 198 (PRAXIS_VAE_NORM_V2): ``_norm_silu_pad_kernel`` (no HAS_B, w-contiguous input: sxw = 1) with the
    same per-pixel math in the same order, re-tiled for bytes in flight. A program owns padded row hp of frame
    t + 2 at INPUT pixels w in [BLOCK_W * pid1, +BLOCK_W) (16-byte aligned w-vectors; output column wp = w + 1;
    the first / last program also writes the zero border columns wp = 0 / W + 1), all C channels.

    Denominator: thread (cta, y) of ATen's reduce kernel sums c = r + S m (r = cta BH + y < S = CT BH) into
    accumulator m % 4 as fma from 0, in increasing m. Here one [4 R, BLOCK_W] tile per (unrolled) trip holds
    rows (i, r) = channels c00 + i S + r, i.e. m = c00 / S + i, accumulator i: one elementwise fma into a
    [4 R, BLOCK_W] accumulator per trip keeps every chain in increasing m (rows past S / C masked to 0, which
    add exactly). Then ((a0 + a1) + a2) + a3, block_y tree, global reduce, sqrt, clamp: the v1 code. Integer
    offsets are int32 (the caller checks every offset fits). Strides are specialized (16-divisibility), so
    loads and channel-contiguous stores vectorize."""
    pid = tl.program_id(0)
    pid1 = tl.program_id(1)
    hp = pid % (H + 2)
    t = pid // (H + 2)
    w = pid1 * BLOCK_W + tl.arange(0, BLOCK_W)
    h = hp - 1
    inside = (hp >= 1) & (hp <= H) & (w < W)                                     # [BLOCK_W]
    pix = (t * sxt + h * sxh + w)[None, :]
    R: tl.constexpr = CTP * BH
    S = CT * BH
    j = tl.arange(0, 4 * R)[:, None]
    jr = j % R
    coff = (j // R) * S + jr
    rmask = (jr < S) & inside[None, :]
    acc = tl.zeros([4 * R, BLOCK_W], tl.float32)
    for c00 in range(0, C, 4 * S * U):
        c0 = c00 + coff
        v0 = tl.load(x_ptr + pix + c0 * sxc, mask=rmask & (c0 < C), other=0.0).to(tl.float32)
        if U >= 2:
            c1 = c0 + 4 * S
            v1 = tl.load(x_ptr + pix + c1 * sxc, mask=rmask & (c1 < C), other=0.0).to(tl.float32)
        if U >= 4:
            c2 = c0 + 8 * S
            c3 = c0 + 12 * S
            v2 = tl.load(x_ptr + pix + c2 * sxc, mask=rmask & (c2 < C), other=0.0).to(tl.float32)
            v3 = tl.load(x_ptr + pix + c3 * sxc, mask=rmask & (c3 < C), other=0.0).to(tl.float32)
        acc = tl.fma(v0, v0, acc)
        if U >= 2:
            acc = tl.fma(v1, v1, acc)
        if U >= 4:
            acc = tl.fma(v2, v2, acc)
            acc = tl.fma(v3, v3, acc)
    f0, f1 = tl.split(tl.permute(tl.reshape(acc, [2, 2, R, BLOCK_W]), (2, 3, 0, 1)))   # [R, W, i1], i0 = 0/1
    a0, a2 = tl.split(f0)
    a1, a3 = tl.split(f1)
    q = _tree(tl.reshape(((a0 + a1) + a2) + a3, [CTP, BH, BLOCK_W]), CTP, BH, BLOCK_W)   # per block: [CTP, W]
    if CTP > 1:
        q = _seq_ctas(q, CTP // BH, BH, BLOCK_W)                                          # [BH, W]
        q = _tree(tl.reshape(q, [1, BH, BLOCK_W]), 1, BH, BLOCK_W)
    d = tl.sqrt_rn(tl.reshape(q, [BLOCK_W]))
    d = tl.where(d < 1e-12, 1e-12, d)                                           # clamp_min(1e-12), NaN kept
    d = tl.where(inside, d, 1.0)[None, :]
    wp = (w + 1)[None, :]
    st = (t + 2) * sot + hp * soh + wp * sow
    sn = (t + 2 - T) * snt + hp * snh + wp * snw
    in_next = t + 2 >= T
    e = tl.arange(0, 2)[None, :]                                                 # border columns 0 / W + 1
    eb = tl.where(e == 0, 0, W + 1)
    emask = ((e == 0) & (pid1 == 0)) | ((e == 1) & (pid1 == tl.num_programs(1) - 1))
    se = (t + 2) * sot + hp * soh + eb * sow
    sne = (t + 2 - T) * snt + hp * snh + eb * snw
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)[:, None]
        valid = inside[None, :] & (c < C)
        x = tl.load(x_ptr + pix + c * sxc, mask=valid, other=0.0).to(tl.float32)
        yv = _div_ieee(x, d).to(tl.float16)                        # F.normalize in fp32, .to(fp16)
        yv = (yv.to(tl.float32) * scale).to(tl.float16)            # * scale (fp16 tensor, fp32 opmath)
        gm = tl.load(g_ptr + c, mask=c < C, other=0.0).to(tl.float32)
        z = yv.to(tl.float32) * gm                                 # fp16 * bf16 gamma -> fp32
        z = z + 0.0                                                # + bias (0.0)
        s = _div_ieee(z, 1.0 + libdevice.exp(-z))                  # silu, fp32 opmath: x / (1 + exp(-x))
        s = tl.where(valid, s, 0.0).to(tl.float16)
        smask = (w[None, :] < W) & (c < C)
        tl.store(o_ptr + c + st, s, mask=smask)
        zm = emask & (c < C)
        zero = tl.zeros([BLOCK_C, 2], tl.float16)
        tl.store(o_ptr + c + se, zero, mask=zm)
        if HAS_N:
            tl.store(n_ptr + c + sn, s, mask=smask & in_next)
            tl.store(n_ptr + c + sne, zero, mask=zm & in_next)


def _last_pow2(n: int) -> int:
    return max(1, 1 << (int(n).bit_length() - 1))


_DEVICE_GRID: dict = {}


def reduce_order(shape, stride, data_ptr: int, device) -> tuple[int, int] | None:
    """ATen's setReduceConfig (Reduce.cuh in this image) for ``torch.linalg.vector_norm(x16, 2, 1, True,
    dtype=fp32)`` on a ``[1, C, T, H, W]`` fp16 tensor: ``(block_height, ctas_per_output)``, which with vt0 = 4
    fix each output's summation order (see ``_norm_silu_pad_kernel``). None where that order is not the one the
    kernel replays (reduction along the fastest-striding dim: block_x_reduce; C below the warp-split threshold).
    Bitwise equal to torch at every served shape and layout (branch 58 S0, job 948); every caller also checks it
    once per shape against main's path."""
    _, C, T, H, W = shape
    N = T * H * W
    out_st = {2: H * W, 3: W, 4: 1}
    co: list = []   # TensorIterator's output dims: size-1 dropped, ordered by output stride, coalesced
    for i in (4, 3, 2):
        if shape[i] == 1:
            continue
        s, si, so = shape[i], stride[i], out_st[i]
        if co and co[-1][1] * co[-1][0] == si and co[-1][2] * co[-1][0] == so:
            co[-1] = (co[-1][0] * s, co[-1][1], co[-1][2])
        else:
            co.append((s, si, so))
    red = stride[1]
    if not co or red < co[0][1]:
        return None
    vec = 4
    if co[0][1] == 1:    # vectorize along output: get_output_vec_size
        for n in [data_ptr // 2, co[0][0], red] + [si for _, si, _ in co[1:]]:
            while n % vec:
                vec //= 2
    else:
        vec = 1
    mnt = 512 // vec     # set_block_dimension
    d0 = _last_pow2(N // vec) if N // vec < mnt else mnt
    d1 = _last_pow2(C) if C < mnt else mnt
    bw = min(d0, 32)
    bh = min(d1, mnt // bw)
    bw = min(d0, mnt // bh)
    if C < min(bh * 16, 256) or bh > 16:
        return None      # no block.y split of C (each warp owns outputs), or a block.y the kernel does not unroll
    vpt = -(-C // bh)
    target = _DEVICE_GRID.get(device)
    if target is None:
        props = torch.cuda.get_device_properties(device)
        target = _DEVICE_GRID[device] = (props.multi_processor_count, props.max_threads_per_multi_processor)
    sms, tpm = target
    grid = -(-(N // vec) // bw)
    ct = 1
    if vpt >= 256 and grid <= sms * (tpm // (bw * bh)):
        ct = min(max(-(-(sms * (tpm // (bw * bh))) // grid), -(-vpt // 256)), -(-vpt // 16))
    if ct > 1 and not (bh <= triton.next_power_of_2(ct) <= 4 * bh):
        return None      # a global_reduce the kernel does not unroll (_seq_ctas: 1, 2 or 4 blocks per thread)
    return bh, ct


def launch_config(C: int, T: int, H: int, W: int) -> tuple[int, int, int, int, int]:
    """The single-pass kernel's tiles for a [1, C, T, H, W] input: (BLOCK_W, BLOCK_C, warps, channels per program,
    channel splits). From a sweep at every served shape (branch 58, job 1059): 32-wide w tiles at the widest
    levels, 16 elsewhere; channels split over programs until the grid has ~752 (small inputs) / ~1504 programs,
    each split recomputing the (L2-resident) denominator."""
    bw = 32 if (W >= 256 or C * T * H * W >= (1 << 25)) else 16
    bc = 32 if C < 256 else 64
    warps = 8 if (C >= 1024 or (bw == 32 and C >= 256)) else 4
    target = 752 if T * H * W <= 4096 else 1504
    n0 = T * (H + 2) * triton.cdiv(W + 2, bw)
    chunks = triton.cdiv(C, bc)
    cpp = triton.cdiv(chunks, max(1, min(chunks, -(-target // n0)))) * bc
    return bw, bc, warps, cpp, triton.cdiv(C, cpp)


def launch(x: Tensor, b16, gamma, scale: float, buf: Tensor, nxt, order: tuple[int, int]) -> None:
    """``_norm_silu_pad_kernel`` on the ``[1, C, T, H, W]`` fp16 input ``x`` (with ``b16``: x is a conv's raw
    output and the norm input is fp16(x + b16)) into the padded buffer ``buf`` ``[1, C, T + 2, H + 2, W + 2]``
    (frames 2.. written; the caller fills the two cache frames), and when ``nxt`` is given into the next cache
    ``[1, C, 2, H + 2, W + 2]`` its frames from the input (the last min(T, 2))."""
    _, C, T, H, W = x.shape
    bh, ct = order
    if b16 is None and x.stride(4) == 1 and _settings.PRAXIS_VAE_NORM_V2:
        cfg = _V2_OVERRIDE.get((C, T, H, W), v2_config(C, T, H, W))
        if cfg is not None and _fits_i32(x, buf, nxt):
            _launch_v2(x, gamma, scale, buf, nxt, order, cfg)
            return
    bw, bc, warps, cpp, splits = launch_config(C, T, H, W)
    grid = (T * (H + 2), triton.cdiv(W + 2, bw), splits)
    ctp = 1 if ct == 1 else triton.next_power_of_2(ct)
    quad = x.stride(1) == 1 and ctp == ct     # channel-contiguous input: wide channel tiles in the reduction
    n = buf if nxt is None else nxt
    fk = _NORM_SILU_PAD.get(warps)
    if fk is None:
        fk = _NORM_SILU_PAD[warps] = FastKernel(_norm_silu_pad_kernel, "ppppp iiii iiii iii iii f i",
                                                num_warps=warps, enable_fp_fusion=False)
    fk(grid, (x, gamma if b16 is None else b16, gamma, buf, n, C, T, H, W, x.stride(1), x.stride(2), x.stride(3),
              x.stride(4), buf.stride(2), buf.stride(3), buf.stride(4), n.stride(2), n.stride(3), n.stride(4),
              float(scale), cpp),
       (bh, ct, ctp, 4, bc, bw, b16 is not None, quad, max(1, min(4, 64 // (4 * ctp * bh))), nxt is not None))


# Launches through kernels/launch.py's FastKernel (the JIT's CompiledKernel for the same specialization, launched
# directly: the same binary), one per num_warps.
_NORM_SILU_PAD: dict = {}


# ---------------------------------------------------------------- V2 (idea 198, PRAXIS_VAE_NORM_V2)

# (C, T, H, W) -> (BLOCK_W, BLOCK_C, warps, U): the V2 tiles where they beat v1 (sweep: experiments/czeo/
# vae_norm156.py sweep, jobs 2445 / 2449: GPU us per launch v1 -> V2, every candidate torch.equal with main's
# two-kernel path); other shapes keep v1 (the small ones need v1's channel splits to fill the GPU). Benchmarks
# override per shape through _V2_OVERRIDE (None: v1).
_V2_TABLE: dict = {
    (256, 4, 112, 416): (32, 64, 4, 2),     # decoder up3: 181.9 -> 149.7 us (48 launches per video decode)
    (512, 4, 56, 208): (32, 128, 8, 2),     # decoder up2: 91.7 -> 65.5 (54)
    (512, 4, 112, 416): (32, 64, 8, 4),     # up3 res0 norm1, (b, t, c, h, w) strides: 357.0 -> 306.4 (10)
    (1024, 4, 56, 208): (32, 128, 8, 1),    # up2 res0 norm1, (b, t, c, h, w) strides: 210.2 -> 187.3 (11)
    (512, 1, 56, 208): (32, 128, 8, 4),     # 31.7 -> 29.4 (2)
    (160, 4, 112, 416): (64, 32, 8, 1),     # encoder L0 chunks: 81.1 -> 66.7 (20 per later encode)
    (320, 4, 56, 208): (32, 64, 8, 2),      # encoder L1 chunks: 53.4 -> 40.6 (15)
    (160, 1, 112, 416): (32, 64, 8, 2),     # encoder L0 first frame: 30.9 -> 26.3 (8)
}
_V2_OVERRIDE: dict = {}


def v2_config(C: int, T: int, H: int, W: int):
    return _V2_TABLE.get((C, T, H, W))


def _fits_i32(x: Tensor, buf: Tensor, nxt) -> bool:
    """Every element offset the V2 kernel forms (int32) fits: the input's and each output's largest offset."""
    lim = 2 ** 31 - 1
    for t in (x, buf) if nxt is None else (x, buf, nxt):
        if sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + t.shape[1] >= lim:
            return False
    return True


def _launch_v2(x: Tensor, gamma, scale: float, buf: Tensor, nxt, order: tuple[int, int], cfg) -> None:
    _, C, T, H, W = x.shape
    bh, ct = order
    bw, bc, warps, u = cfg
    ctp = 1 if ct == 1 else triton.next_power_of_2(ct)
    grid = (T * (H + 2), triton.cdiv(W, bw))
    n = buf if nxt is None else nxt
    fk = _NORM_V2.get(warps)
    if fk is None:
        fk = _NORM_V2[warps] = FastKernel(_norm_silu_pad_v2_kernel, "pppp iiii iii iii iii f",
                                          num_warps=warps, enable_fp_fusion=False)
    fk(grid, (x, gamma, buf, n, C, T, H, W, x.stride(1), x.stride(2), x.stride(3), buf.stride(2), buf.stride(3),
              buf.stride(4), n.stride(2), n.stride(3), n.stride(4), float(scale)),
       (bh, ct, ctp, u, bc, bw, nxt is not None))


_NORM_V2: dict = {}
