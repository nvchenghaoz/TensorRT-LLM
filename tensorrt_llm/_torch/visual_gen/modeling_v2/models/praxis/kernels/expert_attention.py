"""Split-KV attention of the action expert (op praxis.expert_attention, impl "triton").

q [1, H, Q, D], k / v [1, H, KV, D] (any strides with a unit channel stride), dense bool mask [Q, KV]
-> [1, H, Q, D] in q's dtype, scale 1 / sqrt(D). The same math as the reference SDPA (bf16 inputs,
float32 scores, softmax and accumulation, P rounded to the input dtype before the PV product, as the
mem-efficient and flash kernels do), in another order:

  split kernel  grid (S, H): split s of head h runs an online softmax over its fixed key range
                [s * B * BN, (s + 1) * B * BN), reading the bool mask tile by tile, and writes its
                unnormalized float32 accumulator, row max and row sum to a workspace
  merge kernel  grid (H,): combines the S partials in split order 0..S-1 (fixed order, no atomics:
                bitwise reproducible), scales by the IEEE reciprocal of the row sum (div.rn.f32,
                as the reference's epilogue computes 1 / s_prime) and writes the output

One split (the self blocks, KV <= BN) normalizes and stores directly, one launch. The split count is a
function of (Q, KV, H) and the GPU's SM count only, so a shape always reduces in the same order.

The output is written token-major ([1, Q, H, D] storage) and returned as its [1, H, Q, D] transposed
view: the caller's transpose(1, 2).reshape(1, Q, H * D) is then a view (no copy kernel).
"""
from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl

_BN = 64
_MAX_Q = 128


@triton.jit
def _div_rn(a, b):
    # fp32 a / b, IEEE round to nearest, subnormals kept (Triton's '/' lowers to div.full.f32, ~2 ulp)
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _normalize(acc, l):
    # the mem-efficient reference's epilogue: alpha = 1 / s_prime in fp32, then acc * alpha. A row with
    # no allowed key (l == 0, acc == 0) gives 0 * inf = NaN, as acc / l did.
    r = _div_rn(tl.full(l.shape, 1.0, tl.float32), l)
    return acc * r[:, None]


@triton.jit
def _split_kernel(q_ptr, k_ptr, v_ptr, m_ptr, o_ptr, wo_ptr, wm_ptr, wl_ptr,
                  Q, KV, sm_scale, blocks_per_split,
                  q_sh, q_sq, k_sh, k_sk, v_sh, v_sk, m_sq, o_sq, o_sh,
                  D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SINGLE: tl.constexpr):
    sp = tl.program_id(0)
    h = tl.program_id(1)
    nsplit = tl.num_programs(0)
    rm = tl.arange(0, BM)
    rd = tl.arange(0, D)
    rn = tl.arange(0, BN)
    qrow = rm < Q
    h64 = h.to(tl.int64)
    q = tl.load(q_ptr + h64 * q_sh + rm[:, None] * q_sq + rd[None, :], mask=qrow[:, None], other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    start = sp * blocks_per_split * BN
    end = tl.minimum(start + blocks_per_split * BN, KV)
    for n0 in range(start, end, BN):
        cols = n0 + rn
        kval = cols < end
        kt = tl.load(k_ptr + h64 * k_sh + cols[None, :].to(tl.int64) * k_sk + rd[:, None],
                     mask=kval[None, :], other=0.0)
        s = tl.dot(q, kt) * sm_scale
        allow = tl.load(m_ptr + rm[:, None] * m_sq + cols[None, :], mask=qrow[:, None] & kval[None, :],
                        other=0) != 0
        s = tl.where(allow, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + h64 * v_sh + cols[:, None].to(tl.int64) * v_sk + rd[None, :],
                    mask=kval[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if SINGLE:
        out = _normalize(acc, l_i)
        tl.store(o_ptr + h64 * o_sh + rm[:, None] * o_sq + rd[None, :], out.to(o_ptr.dtype.element_ty),
                 mask=qrow[:, None])
    else:
        w = (h64 * nsplit + sp) * BM
        tl.store(wo_ptr + (w + rm[:, None]) * D + rd[None, :], acc)
        tl.store(wm_ptr + w + rm, m_i)
        tl.store(wl_ptr + w + rm, l_i)


@triton.jit
def _merge_kernel(o_ptr, wo_ptr, wm_ptr, wl_ptr, Q, nsplit, o_sq, o_sh,
                  D: tl.constexpr, BM: tl.constexpr):
    h = tl.program_id(0)
    h64 = h.to(tl.int64)
    rm = tl.arange(0, BM)
    rd = tl.arange(0, D)
    base = h64 * nsplit * BM
    m = tl.full([BM], float("-inf"), tl.float32)
    for s in range(0, nsplit):
        m = tl.maximum(m, tl.load(wm_ptr + base + s * BM + rm))
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for s in range(0, nsplit):
        w = tl.exp(tl.load(wm_ptr + base + s * BM + rm) - m_safe)
        l = l + tl.load(wl_ptr + base + s * BM + rm) * w
        acc = acc + tl.load(wo_ptr + (base + s * BM + rm[:, None]) * D + rd[None, :]) * w[:, None]
    out = _normalize(acc, l)
    tl.store(o_ptr + h64 * o_sh + rm[:, None] * o_sq + rd[None, :], out.to(o_ptr.dtype.element_ty),
             mask=(rm < Q)[:, None])


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def split_plan(q_len: int, kv_len: int, heads: int, sm_count: int, block_n: int = _BN) -> tuple[int, int]:
    """(splits, key blocks per split) for a shape: about one wave of (split, head) programs."""
    n_blocks = triton.cdiv(kv_len, block_n)
    want = max(1, min(n_blocks, sm_count // heads))
    per = triton.cdiv(n_blocks, want)
    return triton.cdiv(n_blocks, per), per


def supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> bool:
    """Batch 1, one head count, bf16 / fp16, power-of-two D in [16, 128], Q <= 128, unit channel
    stride, a [Q, KV] bool mask with unit key stride. Metadata only (no host sync)."""
    if not (q.is_cuda and q.dim() == 4 and k.dim() == 4 and v.dim() == 4 and mask.dim() == 2):
        return False
    _, h, ql, d = q.shape
    kvl = k.shape[2]
    return (q.shape[0] == 1 and k.shape[0] == 1 and v.shape[0] == 1
            and k.shape[1] == h and v.shape[1] == h and k.shape[3] == d and v.shape[3] == d
            and v.shape[2] == kvl and q.dtype in (torch.bfloat16, torch.float16)
            and k.dtype == q.dtype and v.dtype == q.dtype
            and d in (16, 32, 64, 128) and 1 <= ql <= _MAX_Q and kvl >= 1
            and q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1
            and mask.dtype == torch.bool and tuple(mask.shape) == (ql, kvl) and mask.stride(1) == 1
            and mask.device == q.device)


def expert_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
                     *, num_warps: int = 4) -> torch.Tensor:
    _, h, ql, d = q.shape
    kvl = k.shape[2]
    bm = max(16, triton.next_power_of_2(ql))
    nsplit, per = split_plan(ql, kvl, h, _sm_count(q.device.index or 0))
    out = torch.empty(1, ql, h, d, device=q.device, dtype=q.dtype)
    m8 = mask.view(torch.uint8)
    scale = 1.0 / math.sqrt(d)
    single = nsplit == 1
    if single:
        wo = wm = wl = out   # unused
    else:
        wo = torch.empty(h * nsplit * bm * d, device=q.device, dtype=torch.float32)
        wml = torch.empty(2 * h * nsplit * bm, device=q.device, dtype=torch.float32)
        wm, wl = wml[: h * nsplit * bm], wml[h * nsplit * bm:]
    _split_kernel[(nsplit, h)](
        q, k, v, m8, out, wo, wm, wl, ql, kvl, scale, per,
        q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2), m8.stride(0),
        out.stride(1), out.stride(2),
        D=d, BM=bm, BN=_BN, SINGLE=single, num_warps=num_warps)
    if not single:
        _merge_kernel[(h,)](out, wo, wm, wl, ql, nsplit, out.stride(1), out.stride(2),
                            D=d, BM=bm, num_warps=num_warps)
    return out.transpose(1, 2)
