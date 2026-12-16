"""Fused causal-conv inputs of the Wan2.2 VAE: ops ``praxis.vae_encode`` / ``praxis.vae_decode``, impl ``fused``.

Under fp16 autocast, diffusers' ``AutoencoderKLWan`` feeds every residual-block and head convolution with
``WanRMS_norm`` (``F.normalize`` of ``x.float()``, ``.to(fp16)``, ``* scale`` in fp16, ``* gamma`` bf16 -> fp32,
``+ 0.0``), SiLU in fp32, a clone of the causal cache, ``torch.cat`` with the cache, ``F.pad`` and the autocast
cast to fp16: about ten full-tensor passes, four of them in fp32. Here the norm's denominator comes from torch's
own reduction (``F.normalize`` calls ``x.float().norm(2, 1, keepdim=True).clamp_min(1e-12)``; this calls
``torch.linalg.vector_norm(x, 2, 1, True, dtype=fp32)``, the same fp32 reduction without the fp32 copy), and
one Triton kernel does the rest of the chain with the same IEEE fp32 / fp16 roundings (``div_rn``, libdevice
``expf``, no FMA contraction), writing fp16 straight into the zero-padded conv input
``[1, C, T + 2, H + 2, W + 2]``. Where the reduction order of that vector_norm is known (ATen's setReduceConfig
replayed per shape and layout, ``vae_single_pass.reduce_order``; every served norm input), one kernel
(``vae_single_pass``) computes the denominator in that order itself and then the chain, so the norm input is read
from DRAM once (S1); the first time an input shape / layout is met main's two-kernel path writes the buffer and
the single pass runs on a scratch copy, kept only if bitwise equal. A residual block's conv1 output feeds only
conv2's norm, so conv1 hands over its raw channels-last output (``_Raw``) and the single pass adds the bias as it
loads, instead of an NCDHW copy written and read back (S3), behind the same first-sight check.
The two causal-cache frames sit in the buffer's first two time slots, stored in
fp16: main only ever uses its fp32 cache through the conv's fp16 cast, so the conv sees the same bits. The conv
then runs as ``F.conv3d`` on that buffer with the conv's fp16 weight and bias (what autocast casts them to,
derived once per conv and checked to round-trip). The encoder's 12-channel ``conv_in`` gets 4 zero channels on
its input and weight (``pad_cast16``), the padding cudnn otherwise applies itself, so it picks a faster
16-channel kernel with the same sums (torch.equal at the served shapes).

Channels-last: with NCDHW tensors cudnn's fp16 kernels transpose the input and the weight to NHWC on every call
and the output back, and torch adds the bias in another pass. Here the padded buffer is written NDHWC by the
kernel above (loads along w, stores along c), the fp16 weight is kept NDHWC, the conv runs without bias, and one
kernel copies its output to NCDHW adding the bias and, for a block's second conv, the residual (each add in fp32
rounded to fp16, as torch's fp16 adds). Everything after the conv sees main's tensors (NCDHW, same bits). cudnn's
NHWC kernel is the one main's transposes feed, so the conv's bits are main's; where cudnn picks another kernel
or split for NDHWC descriptors (a few encoder shapes) that conv keeps main's path: the first time a conv meets an
input shape both paths run and the channels-last one is kept only if bitwise equal (the model's warmup meets the
served shapes).

The decoder's upsamplers and their DupUp3D shortcut add run fused too (see ``_upsample``): time_conv and the
resample Conv2d channels-last on derived fp16 weights behind the same per-shape bitwise guard, one Triton gather
writing the Conv2d's NHWC input (interleave + nearest x2) and one epilogue adding its bias and the shortcut.

Everything else (1x1 shortcut convs, the encoder's downsamplers, attention, average shortcuts, quant convs) runs
the diffusers modules themselves, with the same per-conv feature-cache protocol. The modules' parameters are used
as loaded; nothing is copied or patched (derived fp16 copies are plain attributes).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn
from triton.language.extra import libdevice

from ..runtime import ops
from ..runtime import settings as _praxis_settings
from ..runtime import settings as _settings

from ..ops import components as _components  # noqa: F401  (registers the reference ops implemented here)
from ..components.backbone import patch, unpatch
from ..components.vae import POLICY_PATCH, PraxisVae, _fp16_autocast
from . import vae_single_pass as _sp
from .launch import FastKernel

CACHE_T = 2


@triton.jit(do_not_specialize=["C", "T", "H", "W", "sxc", "sxt", "sxh", "sxw", "sdt", "sdh", "sdw", "sot", "soh",
                               "sow"])   # (a float is never specialized: "scale" needs no entry)
def _rms_silu_pad_kernel(x_ptr, d_ptr, g_ptr, o_ptr, C, T, H, W, sxc, sxt, sxh, sxw, sdt, sdh, sdw, sot, soh, sow,
                         scale, BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    """A [BLOCK_C, BLOCK_W] tile of the padded channels-last output row o[:, t + 2, hp, :] of silu(rms_norm(x))
    (zeros on the spatial border): loads run along w (x is NCDHW), stores along c (o is NDHWC, c stride 1)."""
    pid = tl.program_id(0)
    hp = (pid % (H + 2)).to(tl.int64)
    t = (pid // (H + 2)).to(tl.int64)
    wp = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)[None, :]
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)[:, None]
    h = hp - 1
    w = wp - 1
    inside = (hp >= 1) & (hp <= H) & (wp >= 1) & (wp <= W)
    valid = inside & (c < C)
    x = tl.load(x_ptr + c.to(tl.int64) * sxc + t * sxt + h * sxh + w * sxw, mask=valid, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + t * sdt + h * sdh + w * sdw, mask=inside, other=1.0)
    y = libdevice.div_rn(x, d).to(tl.float16)                  # F.normalize in fp32, .to(fp16)
    y = (y.to(tl.float32) * scale).to(tl.float16)              # * scale (fp16 tensor, fp32 opmath)
    g = tl.load(g_ptr + c, mask=c < C, other=0.0).to(tl.float32)
    z = y.to(tl.float32) * g                                   # fp16 * bf16 gamma -> fp32
    z = z + 0.0                                                # + bias (0.0)
    s = libdevice.div_rn(z, 1.0 + libdevice.exp(-z))           # silu, fp32 opmath: x / (1 + exp(-x))
    s = tl.where(valid, s, 0.0)
    tl.store(o_ptr + c + (t + 2) * sot + hp * soh + wp.to(tl.int64) * sow, s.to(tl.float16),
             mask=(wp < W + 2) & (c < C))


@triton.jit(do_not_specialize=["M", "C"])
def _to_ncdhw_kernel(y_ptr, b_ptr, r_ptr, o_ptr, M, C, HAS_RES: tl.constexpr, BLOCK_M: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    """o[c, m] = (y[m, c] + b[c]) (+ r[c, m]), each add in fp32 rounded to fp16 as torch's fp16 adds do:
    the conv's bias add and the residual add, fused into the channels-last -> NCDHW copy."""
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    mask = (m < M) & (c < C)
    y = tl.load(y_ptr + m.to(tl.int64) * C + c, mask=mask, other=0.0)
    b = tl.load(b_ptr + c, mask=c < C, other=0.0)
    y = (y.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
    dst = c.to(tl.int64) * M + m
    if HAS_RES:
        r = tl.load(r_ptr + dst, mask=mask, other=0.0)
        y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.float16)
    tl.store(o_ptr + dst, y, mask=mask)


@triton.jit(do_not_specialize=["M", "C"])
def _to_ncdhw_rb_kernel(y_ptr, b_ptr, g_ptr, gb_ptr, o_ptr, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    """``_to_ncdhw_kernel`` with the residual h = fp16(g + gb) formed as it loads (a 1x1x1 shortcut's GEMM output
    ``g``, NCDHW, and its fp16 bias ``gb``: main's ``output.add_(bias)`` after the shortcut's GEMM):
    o[c, m] = fp16(fp16(y[m, c] + b[c]) + fp16(g[c, m] + gb[c])), each add in fp32 rounded to fp16."""
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    mask = (m < M) & (c < C)
    y = tl.load(y_ptr + m.to(tl.int64) * C + c, mask=mask, other=0.0)
    b = tl.load(b_ptr + c, mask=c < C, other=0.0)
    y = (y.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
    dst = c.to(tl.int64) * M + m
    g = tl.load(g_ptr + dst, mask=mask, other=0.0)
    gb = tl.load(gb_ptr + c, mask=c < C, other=0.0)
    r = (g.to(tl.float32) + gb.to(tl.float32)).to(tl.float16)
    y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.float16)
    tl.store(o_ptr + dst, y, mask=mask)


# Launches through kernels/launch.py's FastKernel (the JIT's CompiledKernel for the same specialization, launched
# directly: the same binary, less host time per launch); kernel bodies and options as the JIT launches had them.
_RMS_SILU_PAD = FastKernel(_rms_silu_pad_kernel, "pppp iiii iiii iii iii f", num_warps=4, enable_fp_fusion=False)
_TO_NCDHW = FastKernel(_to_ncdhw_kernel, "pppp ii", num_warps=4, enable_fp_fusion=False)
_TO_NCDHW_RB = FastKernel(_to_ncdhw_rb_kernel, "ppppp ii", num_warps=4, enable_fp_fusion=False)


def _cl_buffer(C: int, T: int, H: int, W: int, device) -> Tensor:
    """The padded fp16 conv input ``[1, C, T + 2, H + 2, W + 2]``, channels-last (NDHWC) as cudnn's kernels read it."""
    return torch.empty((1, C, T + CACHE_T, H + 2, W + 2), device=device, dtype=torch.float16,
                       memory_format=torch.channels_last_3d)


def _norm_denominator(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x, 2.0, 1, True, dtype=torch.float32).clamp_min(1e-12)


_BUFS = "_praxis_cl_bufs"   # per conv: {buffer shape: the conv's persistent padded input buffer}


def _held_buffer(owner: nn.Module, C: int, T: int, H: int, W: int, device) -> tuple[Tensor, bool]:
    """``owner``'s own padded input buffer of this shape (allocated on first sight, then reused by every pass and
    call), and whether it was just allocated.

    A conv's passes with a cache (every pass of a call after its first) write this held buffer, and every pass's
    next cache is the view ``buf[:, :, -2:]`` of its buffer (no clone): the conv's next pass at the same shape moves
    those two frames to the front of the same buffer, at another shape copies them into that buffer's front, in
    both cases before anything rewrites them. A conv's first pass of a call (cache None: zeros) writes a fresh
    buffer, as main, which its cache view keeps alive until the next pass has copied it, so one-shot shapes (the
    first chunk / latent, T = 1) hold no memory. Every pass rewrites the cache frames and the data frames; nothing
    in a held buffer survives into a call except through that call's own cache list."""
    bufs = getattr(owner, _BUFS, None)
    if bufs is None:
        bufs = {}
        object.__setattr__(owner, _BUFS, bufs)   # a plain attribute: not a parameter or buffer of the module
    key = (C, T, H, W, device)
    buf = bufs.get(key)
    if buf is None:
        buf = bufs[key] = _cl_buffer(C, T, H, W, device)
        return buf, True
    return buf, False


def _ring_k(C: int, T: int, H: int, W: int) -> int:
    """Passes a conv's ring at this shape holds (PRAXIS_VAE_RING: an int, or {T: k} per data frames per pass with
    key 0 the default; capped by PRAXIS_VAE_RING_MAX_MIB); 1: none."""
    k = _settings.PRAXIS_VAE_RING
    k = int(k.get(T, k.get(0, 0)) if isinstance(k, dict) else k)
    cap = float(_settings.PRAXIS_VAE_RING_MAX_MIB)
    if k >= 2 and cap > 0:
        frame = C * (H + 2) * (W + 2) * 2
        k = min(k, int((cap * 2**20 // frame - CACHE_T) // T))
    return k if k >= 2 else 1


def _frame_of(buf: Tensor, cache: Tensor | None) -> int | None:
    """The frame offset in ``buf``'s storage at which ``cache`` (a 2-frame window of it, same strides) starts, or
    None (no cache, or another tensor)."""
    if (cache is None or cache.untyped_storage().data_ptr() != buf.untyped_storage().data_ptr()
            or tuple(cache.shape) != tuple(buf.shape[:2]) + (CACHE_T,) + tuple(buf.shape[3:])
            or tuple(cache.stride()) != tuple(buf.stride())):
        return None
    d = cache.storage_offset() - buf.storage_offset()
    fs = buf.stride(2)
    return d // fs if d % fs == 0 and d >= 0 else None


def _held_input(owner: nn.Module, C: int, T: int, H: int, W: int, device, cache: Tensor,
                zero_fresh: bool = False) -> Tensor:
    """``owner``'s held padded input ``[1, C, T + 2, H + 2, W + 2]`` for a pass with ``cache``, its cache frames
    loaded (the same bytes as :func:`_load_cache` into :func:`_held_buffer`'s buffer).

    Ring (idea 128, PRAXIS_VAE_RING = k >= 2): the first time a pass's cache is the conv's previous pass's tail
    at this shape (the held buffer's frames T..T+1, which today's buffer moves to its front), the buffer becomes a
    ring ``[1, C, 2 + k T, H + 2, W + 2]`` (allocated in the model's warmup, then reused by every call). A pass's
    input is the window ``ring[:, :, s:s + T + 2]`` with s the frame its cache starts at (the previous window's
    last two frames): nothing is copied while the window fits; else the cache frames move to the front (one 2-frame
    move per k passes) and s = 0. The cursor is the incoming cache view itself, so nothing outside a call's own
    cache list carries between passes or calls. Every window is channels-last contiguous (N = 1), and every pass
    still writes its window's data frames; ``zero_fresh`` (pad_cast) zeroes a new buffer or ring once."""
    bufs = getattr(owner, _BUFS, None)
    if bufs is None:
        bufs = {}
        object.__setattr__(owner, _BUFS, bufs)
    key = (C, T, H, W, device)
    buf = bufs.get(key)
    if buf is None:
        buf = bufs[key] = _cl_buffer(C, T, H, W, device)
        if zero_fresh:
            buf.zero_()
        _load_cache(buf, cache)
        return buf
    L = buf.shape[2]
    off = _frame_of(buf, cache)
    if L == T + CACHE_T:
        k = _ring_k(C, T, H, W) if off == T else 1
        if k < 2:
            _load_cache(buf, cache)
            return buf
        ring = _ring_buffer(C, k * T, H, W, device)
        if zero_fresh:
            ring.zero_()
        ring[:, :, :CACHE_T].copy_(cache)   # the old buffer's tail (another storage)
        bufs[key] = ring
        return ring[:, :, :T + CACHE_T]
    if off is not None and off + T + CACHE_T <= L:
        return buf[:, :, off:off + T + CACHE_T]   # the cache frames are already in place
    view = buf[:, :, :T + CACHE_T]
    if off is None:
        _load_cache(view, cache)
    else:
        view[:, :, :CACHE_T].copy_(cache)   # off > T >= 1 here (off + T + 2 > 2 + k T): disjoint frames
    return view


_RING_POOL: dict = {}   # device -> torch.cuda.MemPool holding the rings


def _ring_buffer(C: int, T: int, H: int, W: int, device) -> Tensor:
    """A ring (``_cl_buffer`` of T data frames) from its own CUDA memory pool: the rings are allocated once, in
    the warmup's VAE passes between activations, and in the main pool they would split its segments (job 1941:
    the server's reserve grew 1.8 GiB more than its peak allocation); in their own pool they sit side by side."""
    device = torch.device(device)
    use = getattr(torch.cuda, "use_mem_pool", None)
    if device.type != "cuda" or use is None or not hasattr(torch.cuda, "MemPool"):
        return _cl_buffer(C, T, H, W, device)
    pool = _RING_POOL.get(device)
    if pool is None:
        pool = _RING_POOL[device] = torch.cuda.MemPool()
    try:
        ctx = use(pool, device=device)
    except TypeError:   # an older signature: the current device
        ctx = use(pool)
    with ctx:
        return _cl_buffer(C, T, H, W, device)


def ring_report(model: nn.Module) -> dict:
    """The VAE convs' held buffers: rings (count, MiB, frames per (C, T, H, W)) and plain buffers (count, MiB)."""
    rings, plain, rb, pb = {}, 0, 0, 0
    for m in model.modules():
        for (C, T, H, W, _), b in (getattr(m, _BUFS, None) or {}).items():
            n = b.numel() * b.element_size()
            if b.shape[2] != T + CACHE_T:
                k = f"{C}x{T}x{H}x{W}:{b.shape[2]}f"
                rings[k] = rings.get(k, 0) + 1
                rb += n
            else:
                plain += 1
                pb += n
    return {"rings": rings, "ring_mib": round(rb / 2**20), "plain": plain, "plain_mib": round(pb / 2**20)}


def _layout(buf: Tensor) -> tuple | None:
    """None for a buffer of its own; for a ring window, (strides, storage offset): a guard key part, so each
    first-sight check also runs at each window layout."""
    if buf.storage_offset() == 0 and buf.untyped_storage().nbytes() == buf.numel() * buf.element_size():
        return None
    return tuple(buf.stride()), buf.storage_offset()


def _load_cache(buf: Tensor, cache: Tensor | None) -> None:
    """Frames 0..1 of ``buf`` = ``cache`` (zeros for None): main's ``zero_`` / ``copy_``, the same bytes."""
    dst = buf[:, :, :CACHE_T]
    if cache is None:
        dst.zero_()
    elif cache.untyped_storage().data_ptr() != buf.untyped_storage().data_ptr():
        dst.copy_(cache)
    elif cache.data_ptr() == buf[:, :, -CACHE_T:].data_ptr() and tuple(cache.shape) == tuple(dst.shape):
        # this buffer's own last frames T..T+1 (the conv's previous pass at this shape): move them to 0..1. For
        # T >= 2 the ranges are disjoint; for T = 1 they overlap, so frame by frame in increasing order (frame 1
        # -> 0 is read before frame 2 -> 1 overwrites it).
        if buf.shape[2] >= 2 * CACHE_T:
            dst.copy_(cache)
        else:
            for f in range(CACHE_T):
                buf[:, :, f].copy_(cache[:, :, f])
    else:
        dst.copy_(cache.clone())


def norm_silu_pad(x: Tensor, norm: nn.Module, cache: Tensor | None,
                  owner: nn.Module | None = None) -> tuple[Tensor, Tensor]:
    """The fp16 padded conv input of ``silu(norm(x))`` after ``cache``, and the next cache (its last 2 frames).

    With ``owner`` (the conv) the buffer is the conv's held one when a cache comes in (:func:`_held_buffer`), and
    the next cache a view of the buffer; without, a fresh buffer and a cloned cache (main's).

    S1: where the denominator's reduction order is known (:func:`_sp_key`) and the single pass was found bitwise
    equal at this input shape / layout, one kernel (``vae_single_pass``) writes the buffer's data frames; the
    first time, main's two-kernel path (:func:`_rms_main`) writes them and the single pass runs on a scratch copy
    (:func:`_sp_probe`)."""
    if not (norm.channel_first and isinstance(norm.bias, float) and norm.bias == 0.0):
        raise ValueError("fused VAE norm expects WanRMS_norm(channel_first=True, bias=False)")
    if isinstance(x, _Raw):
        return _norm_silu_pad_raw(x, norm, cache, owner)
    b, C, T, H, W = x.shape
    if b != 1:
        raise ValueError("fused VAE path takes batch 1")
    buf = _conv_input(C, T, H, W, x.device, cache, owner)
    _norm_into(x, norm, buf)
    nxt = buf[:, :, -CACHE_T:]
    return buf, (nxt.clone() if owner is None else nxt)


def _norm_into(x: Tensor, norm: nn.Module, buf: Tensor) -> None:
    """The data frames of ``buf`` (cache frames loaded) = main's conv input of ``silu(norm(x))``: the single pass
    where it was found bitwise equal at this input shape / layout and buffer layout, else main's two kernels."""
    key = _sp_key(tuple(x.shape), tuple(x.stride()), x.data_ptr(), x.device) \
        if _S1 and x.dtype == torch.float16 and x.is_cuda else None
    lay = _layout(buf)
    ck = key if key is None or lay is None else key + (lay,)   # a ring window: checked at its own layout
    ok = None if key is None else _NORM_CHECKED.get(ck)
    if ok:
        _sp.launch(x, None, norm.gamma.reshape(-1), norm.scale, buf, None, key[3])
    else:
        _rms_main(x, norm, buf)
        if key is not None and ok is None:
            _NORM_CHECKED[ck] = _sp_probe(x, None, norm, buf, key[3])


_S1 = True               # single-pass conv inputs (off: main's two-kernel path, for A/B)
_NORM_CHECKED: dict = {}  # _sp_key: the single pass is bitwise main's two-kernel conv input there
_S3 = True               # conv1 -> conv2 raw hand-off, no NCDHW tensor (off: main's hand-off, for A/B)
_S3_CHECKED: dict = {}   # _s3_key: the raw single pass is bitwise main's conv2 input from the NCDHW tensor


class _Raw:
    """A residual block's conv1 output before its bias: the conv's channels-last fp16 output ``y`` and its fp16
    bias. Main's tensor is ``a = fp16(y + b)`` NCDHW (``_finish_cl``), read only by conv2's norm, which reads ``y``
    instead (:func:`_norm_silu_pad_raw`). While the hand-off at this shape is unchecked, ``a`` rides along (the
    served conv path's tensor), so conv2's input checks it in the same pass."""

    __slots__ = ("y", "b16", "a")

    def __init__(self, y: Tensor, b16: Tensor, a: Tensor | None = None):
        self.y, self.b16, self.a = y, b16, a

    @property
    def shape(self):
        return self.y.shape

    def materialize(self) -> Tensor:
        return self.a if self.a is not None else _finish_cl(self.y, self.b16, None)


def _s3_key(y: Tensor) -> tuple | None:
    """The raw hand-off's guard key: (shape, y's strides, chunks, order), the order that of main's denominator of
    ``a`` (a fresh contiguous tensor; per chunk with several chunks, see :func:`_sp_key`)."""
    shape = tuple(y.shape)
    _, C, T, H, W = shape
    k = _sp_key(shape, (C * T * H * W, T * H * W, H * W, W, 1), 0, y.device)
    return None if k is None else (shape, tuple(y.stride())) + k[2:]


def _raw_out(y: Tensor, b16: Tensor) -> Tensor | _Raw | None:
    """A residual block's conv1 output (channels-last ``y``, bias ``b16`` not yet added): handed over raw where the
    hand-off at this shape is not known to differ, else main's NCDHW tensor (None where ``y`` is not channels-last
    fp16, as ``_finish_cl``)."""
    if y.dtype != torch.float16 or y.shape[0] != 1 or not y.is_contiguous(memory_format=torch.channels_last_3d):
        return None
    key = _s3_key(y)
    ok = None if key is None else _S3_CHECKED.get(key)
    if key is None or ok is False:
        return _finish_cl(y, b16, None)
    return _Raw(y, b16) if ok else _Raw(y, b16, _finish_cl(y, b16, None))


def _norm_silu_pad_raw(r: _Raw, norm: nn.Module, cache: Tensor | None,
                       owner: nn.Module | None) -> tuple[Tensor, Tensor]:
    """``norm_silu_pad(fp16(y + b), ...)`` without forming that tensor: the single pass adds the bias as it loads.
    Unchecked at this shape: main's input from ``a`` (which rides along) into the buffer, the raw single pass on a
    scratch copy, kept only if bitwise equal; where it does not apply or the check failed, ``a`` is formed."""
    key = _s3_key(r.y)
    ok = None if key is None else _S3_CHECKED.get(key)
    if not ok and (key is None or ok is False or r.a is None):
        return norm_silu_pad(r.materialize(), norm, cache, owner)
    _, C, T, H, W = r.y.shape
    buf = _conv_input(C, T, H, W, r.y.device, cache, owner)
    lay = _layout(buf)
    if lay is not None:   # a ring window: the hand-off checked at its own layout too
        key = key + (lay,)
        ok = _S3_CHECKED.get(key)
    if ok:
        _sp.launch(r.y, r.b16, norm.gamma.reshape(-1), norm.scale, buf, None, key[3])
    else:
        _norm_into(r.materialize(), norm, buf)   # main's input from ``a`` (formed here if it did not ride along)
        if ok is None:
            _S3_CHECKED[key] = _sp_probe(r.y, r.b16, norm, buf, key[3])
    nxt = buf[:, :, -CACHE_T:]
    return buf, (nxt.clone() if owner is None else nxt)


def _conv_input(C: int, T: int, H: int, W: int, device, cache: Tensor | None, owner: nn.Module | None) -> Tensor:
    """The padded input buffer of a norm-fed conv with its cache frames loaded (main's: the owner's held buffer
    (or its ring window, :func:`_held_input`) when a cache comes in, else a fresh one)."""
    if owner is None or cache is None:
        buf = _cl_buffer(C, T, H, W, device)
        _load_cache(buf, cache)
        return buf
    return _held_input(owner, C, T, H, W, device, cache)


def _sp_key(shape: tuple, stride: tuple, data_ptr: int, device) -> tuple | None:
    """The single pass's guard key for a norm input of this shape / strides: (shape, strides, chunks, order), the
    order (``vae_single_pass.reduce_order``) that of main's denominator: torch's vector_norm on the input itself,
    or with ``_CHUNKS[0]`` = n > 1 chunks in the frame axis on each chunk's contiguous copy (``_op``'s per-chunk
    passes, whose bits a batched pass keeps). None where the order is not one the kernel replays."""
    n = _CHUNKS[0]
    if n > 1:
        _, C, T, H, W = shape
        tc = T // n
        if tc * n != T:
            return None
        order = _sp.reduce_order((1, C, tc, H, W), (C * tc * H * W, tc * H * W, H * W, W, 1), 0, device)
    else:
        order = _sp.reduce_order(shape, stride, data_ptr, device)
    return None if order is None else (shape, stride, n, order)


def _sp_probe(x: Tensor, b16: Tensor | None, norm: nn.Module, buf: Tensor, order: tuple[int, int]) -> bool:
    """Whether the single pass on ``x`` (+ ``b16``) gives ``buf`` (main's conv input, cache frames loaded) bitwise:
    run on a scratch buffer with the same cache frames."""
    scratch = torch.empty_like(buf)
    scratch[:, :, :CACHE_T].copy_(buf[:, :, :CACHE_T])
    _sp.launch(x, b16, norm.gamma.reshape(-1), norm.scale, scratch, None, order)
    return bool(scratch.stride() == buf.stride() and torch.equal(scratch, buf))


def _rms_main(x: Tensor, norm: nn.Module, buf: Tensor) -> None:
    """Main's conv input data frames: torch's vector_norm for the denominator, then ``_rms_silu_pad_kernel``."""
    _, C, T, H, W = x.shape
    with torch.autocast(device_type=x.device.type, enabled=False):
        # F.normalize's x.float().norm(2, 1, keepdim=True) without materializing x.float(): the same reduction
        # (fp32 accumulation, same order; bitwise equal at every served shape and layout, probe job 224)
        if _CHUNKS[0] == 1:
            d = torch.linalg.vector_norm(x, 2.0, 1, True, dtype=torch.float32).clamp_min(1e-12)
        else:
            d = _op(norm, _norm_denominator, x)
    gamma = norm.gamma.reshape(-1)
    bc = min(64, triton.next_power_of_2(C))
    grid = (T * (H + 2), triton.cdiv(W + 2, 64), triton.cdiv(C, bc))
    _RMS_SILU_PAD(grid, (x, d, gamma, buf, C, T, H, W, x.stride(1), x.stride(2), x.stride(3), x.stride(4),
                         d.stride(2), d.stride(3), d.stride(4), buf.stride(2), buf.stride(3), buf.stride(4),
                         float(norm.scale)), (bc, 64))


def pad_cast(x: Tensor, cache: Tensor | None, channels: int | None = None,
             owner: nn.Module | None = None) -> tuple[Tensor, Tensor]:
    """The fp16 padded conv input of ``x`` (no norm) after ``cache``, and the next cache.

    ``channels`` > C appends zero input channels (with the conv's weight zero-padded to match, see ``_conv``).
    With ``owner`` and a cache, the conv's held buffer (see :func:`norm_silu_pad`): zeroed once when allocated;
    after that its spatial border and padded channels stay zero (each pass writes only the interior of channels :C
    of the data frames, and cache frames copied from data frames of the conv's own buffers or zeros).
    """
    _, C, T, H, W = x.shape
    if owner is None or cache is None:
        buf = _cl_buffer(channels or C, T, H, W, x.device).zero_()
        buf[:, :C, CACHE_T:, 1:-1, 1:-1].copy_(x)
        if cache is not None:
            buf[:, :, :CACHE_T].copy_(cache)
        nxt = buf[:, :, -CACHE_T:]
        return buf, (nxt.clone() if owner is None else nxt)
    # zeroed when allocated (buffer or ring); the cache loaded before the data frames (with T = 1 or 2 the cache
    # may sit in them)
    buf = _held_input(owner, channels or C, T, H, W, x.device, cache, zero_fresh=True)
    buf[:, :C, CACHE_T:, 1:-1, 1:-1].copy_(x)
    return buf, buf[:, :, -CACHE_T:]


def pad_cast16(x: Tensor, cache: Tensor | None, owner: nn.Module | None = None) -> tuple[Tensor, Tensor]:
    """``pad_cast`` with the input channels zero-padded to a multiple of 16 (the encoder's 12-channel conv_in).

    cudnn pads a 12-channel NCDHW input to 16 channels itself (its NHWC transpose / padding kernels) before the
    implicit GEMM; padding here with exact zeros (input and weight) gives it a 16-channel problem directly, which
    it runs on a faster kernel with the same per-output fp32 sums: torch.equal at every served shape (job 525).
    """
    return pad_cast(x, cache, -(-x.shape[1] // 16) * 16, owner=owner)


_FP16 = "_praxis_fp16_weight"


def _fp16_params(conv: nn.Module, cin: int | None = None) -> tuple[Tensor, Tensor | None]:
    """The conv's weight and bias as autocast casts them (bf16 -> fp16, exact), derived once and kept; the weight
    channels-last (NDHWC), the layout cudnn's fp16 kernels read, so no conv transposes it per call.

    With ``cin`` above the weight's input channels the one derived fp16 weight is zero-padded to ``cin`` input
    channels (for ``pad_cast16`` inputs); a conv is always fed one way, so it keeps a single derived copy.
    """
    got = getattr(conv, _FP16, None)
    w = conv.weight.detach()
    cin = cin or w.shape[1]
    if got is None:
        w16 = w.to(torch.float16)
        b16 = None if conv.bias is None else conv.bias.detach().to(torch.float16)
        for src, dst in ((conv.weight, w16), (conv.bias, b16)):
            if src is not None and not torch.equal(dst.to(src.dtype), src):
                raise ValueError("fused VAE: a conv parameter does not round-trip through fp16")
        if cin != w.shape[1]:
            wp = w16.new_zeros((w16.shape[0], cin) + tuple(w16.shape[2:]))
            wp[:, : w16.shape[1]].copy_(w16)
            w16 = wp
        w16 = w16.contiguous(memory_format=torch.channels_last_3d if w16.dim() == 5 else torch.channels_last)
        got = (w16, b16)
        object.__setattr__(conv, _FP16, got)   # a plain attribute: not a parameter or buffer of the module
    if got[0].shape[1] != cin:
        raise ValueError(f"fused VAE: conv derived for {got[0].shape[1]} input channels, fed {cin}")
    return got


_CHECKED = "_praxis_cl_checked"   # per conv: {input shape: the channels-last path is bitwise main's}


def _conv_main(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor | None, residual: Tensor | None) -> Tensor:
    """Main's conv: ``F.conv3d`` on the NCDHW padded buffer and NCDHW fp16 weight (cudnn transposes both and the
    output), then the residual add."""
    y = F.conv3d(buf.contiguous(), w16.contiguous(), b16, conv.stride, conv.padding, conv.dilation, conv.groups)
    return y if residual is None else y + _materialize(residual)


def _conv(conv: nn.Module, buf: Tensor, residual: Tensor | None = None, raw: bool = False,
          zero: bool = False) -> Tensor | _Raw:
    """``nn.Conv3d.forward`` under fp16 autocast on the padded fp16 input (+ ``residual``), with the fp16
    parameters derived once (zero-padded to the buffer's input channels, see ``pad_cast16``).

    The conv runs channels-last (buffer and weight NDHWC: cudnn's NHWC kernel without its input, weight and
    output transposes) and one kernel writes its output NCDHW with the bias (and residual) added. The first time
    a conv meets an input shape both this and main's path run and the channels-last one is kept only if it is
    bitwise equal (for a few encoder shapes cudnn picks another kernel or split for NDHWC descriptors; those
    keep main's path). The model's warmup meets the served shapes. With ``raw`` (a residual block's conv1, no
    residual) the channels-last output may come back as a :class:`_Raw` hand-off for conv2's input.

    ``zero``: the buffer's cache frames are zeros (the pass's first chunk / latent, cache None); with one data
    frame the conv may run on that frame alone with the weight's last temporal tap (:func:`_tap1`)."""
    if tuple(conv._padding) != (1, 1, 1, 1, 2, 0) or tuple(conv.padding) != (0, 0, 0):
        raise ValueError(f"fused VAE conv expects a 3x3x3 causal conv, got padding {conv._padding}")
    if zero and _TAP1 and buf.shape[2] == CACHE_T + 1:
        out = _tap1(conv, buf, residual, raw)
        if out is not None:
            return out
    w16, b16 = _fp16_params(conv, buf.shape[1])
    checked = getattr(conv, _CHECKED, None)
    if checked is None:
        checked = {}
        object.__setattr__(conv, _CHECKED, checked)
    lay = _layout(buf)
    key = tuple(buf.shape) if lay is None else (tuple(buf.shape), lay)   # a ring window: checked at its layout
    ok = checked.get(key)
    if ok is False or b16 is None or not buf.is_contiguous(memory_format=torch.channels_last_3d):
        return _conv_main(conv, buf, w16, b16, residual)
    if ok is None:
        _decide_split(conv, buf, w16)
    out = _conv_cl(conv, buf, w16, b16, residual, raw)
    if ok is None:
        ref = _conv_main(conv, buf, w16, b16, residual)
        got = out.materialize() if isinstance(out, _Raw) else out
        checked[key] = bool(got is not None and ref.dtype == got.dtype and ref.stride() == got.stride()
                            and torch.equal(ref, got))
        if checked[key] and isinstance(out, _Raw):
            # conv2's input checks the hand-off against main's tensor (also where it is checked at another
            # buffer layout only: a ring window's first sight decides conv1 and conv2 in the same pass)
            return _Raw(out.y, out.b16, ref)
        return ref
    return out if out is not None else _conv_main(conv, buf, w16, b16, residual)


def _conv_cl(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None,
             raw: bool = False) -> Tensor | _Raw | None:
    """The channels-last conv, its output NCDHW with bias (and residual); None where it does not apply. With
    ``raw`` and no residual, its raw output for conv2's input (:func:`_raw_out`)."""
    if _cutlass_enc_on():
        out = _cutlass_enc(conv, buf, w16, b16, residual, raw)
        if out is not None:
            return out
    return _conv_cl_main(conv, buf, w16, b16, residual, raw)


def _conv_cl_main(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None,
                  raw: bool = False) -> Tensor | _Raw | None:
    split = _split_plan(conv, buf) if SPLIT_COUT else None
    if split is None and not (raw and residual is None) and _cutlass_on():
        out = _cutlass_ncdhw(conv, buf, w16, b16, residual)
        if out is not None:
            return out
    if split is not None:   # a split-Cout plan kept for this input shape (_decide_split): the same bits
        y = split(buf, w16)
    else:
        y = F.conv3d(buf, w16, None, conv.stride, conv.padding, conv.dilation, conv.groups)
    return _raw_out(y, b16) if raw and residual is None else _finish_cl(y, b16, residual)


# CUTLASS conv + NCDHW epilogue (idea 124, kernels/vae_cutlass.py): at the decoder's residual-block conv2 shapes of
# ``vae_cutlass.CONFIGS``, F.conv3d (cudnn, channels-last) + _finish_cl run as one kernel with the same bits: a K-tile-64
# CUTLASS mainloop (cudnn's k16 chain there) whose epilogue adds the bias and the residual with _to_ncdhw's roundings
# and stores NCDHW, so the conv's NDHWC output is never written and read back. Each conv decides once per buffer shape
# at its first sight (the model's warmup): kept only if torch.equal with F.conv3d + _finish_cl on the input itself and
# on a seeded random probe of its shape (with and without the residual); else, or where the kernel does not build,
# main's path. PRAXIS_VAE_CUTLASS_CONV (settings; default off) or CUTLASS_CONV (a module override for A/B) turns it on.
CUTLASS_CONV: bool | None = None
_CUTLASS = "_praxis_cutlass"   # per conv: {buffer shape: config id kept, or None (main's path)}


def _cutlass_on() -> bool:
    if CUTLASS_CONV is not None:
        return CUTLASS_CONV
    from ..runtime import settings as _praxis_settings
    return bool(getattr(_praxis_settings, "PRAXIS_VAE_CUTLASS_CONV", False))


def _cutlass_fusable(buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None) -> bool:
    if (buf.shape[0] != 1 or buf.dtype != torch.float16 or w16.dtype != torch.float16 or b16 is None
            or tuple(w16.shape[2:]) != (3, 3, 3) or not buf.is_contiguous(memory_format=torch.channels_last_3d)
            or not w16.is_contiguous(memory_format=torch.channels_last_3d) or buf.data_ptr() % 16):
        return False
    if residual is None:
        return True
    if isinstance(residual, _Biased):   # a 1x1x1 shortcut's GEMM output + bias: materialized before the kernel
        residual = residual.g
    _, _, D, H, W = buf.shape
    # NCDHW or any layout with contiguous H x W planes (the upsampler's [t][c]-ordered output, up block 1 resnet 0):
    # main's _finish_cl adds a non-contiguous residual after its copy, with the same fp32 add rounded to fp16
    s = residual.stride()
    return bool(residual.dtype == torch.float16 and tuple(residual.shape) == (1, w16.shape[0], D - 2, H - 2, W - 2)
                and s[4] == 1 and s[3] == W - 2 and s[1] > 0 and s[2] > 0)


def _cutlass_ncdhw(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None) -> Tensor | None:
    """The conv's NCDHW output (bias, residual added) from the CUTLASS kernel where this conv kept it at this buffer
    shape, else None (main's path). At a shape's first sight: decided here (main's output returned)."""
    if (tuple(conv.stride) != (1, 1, 1) or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1
            or not _cutlass_fusable(buf, w16, b16, residual)):
        return None
    from . import vae_cutlass
    plans = getattr(conv, _CUTLASS, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _CUTLASS, plans)
    lay = _layout(buf)
    # a ring window (PRAXIS_VAE_RING): decided at its own (shape, strides, storage offset), one first sight per window
    # layout (the model's warmup meets every served one: its second decode), as the channels-last guard in _conv is
    key = tuple(buf.shape) if lay is None else (tuple(buf.shape), lay)
    if key in plans:
        cfg = plans[key]
        if cfg is None:
            return None
        if isinstance(residual, _Biased) and residual.a is None and _cutlass_rb_on():
            out = _cutlass_rb(conv, buf, w16, b16, residual, cfg, key)
            if out is not None:
                return out
        # a _Biased shortcut residual (idea 106): main's h = g.add_(bias) (fp32 add rounded to fp16) materialized
        # first, then the kernel's epilogue adds it as it adds main's residual
        return vae_cutlass.conv_ncdhw(buf, w16, b16, _materialize(residual), cfg)
    residual = _materialize(residual)
    cfg = vae_cutlass.config_for(buf, w16)
    plans[key] = None
    ref = _finish_cl(F.conv3d(buf, w16, None), b16, residual)
    if cfg is None or ref is None:
        return ref
    try:
        ok = _same(vae_cutlass.conv_ncdhw(buf, w16, b16, residual, cfg), ref)
        g = torch.Generator(device=buf.device).manual_seed(20261215)
        probe = torch.empty_like(buf, memory_format=torch.channels_last_3d)
        probe.copy_(torch.randn(buf.shape, generator=g, device=buf.device, dtype=torch.float32))
        rp = None
        if residual is not None:   # the residual's own layout
            rp = torch.empty_strided(residual.shape, residual.stride(), device=buf.device, dtype=torch.float16)
            rp.copy_(torch.randn(residual.shape, generator=g, device=buf.device, dtype=torch.float32))
        yp = F.conv3d(probe, w16, None)
        for r in ((rp, None) if rp is not None else (None,)):
            ok = ok and _same(vae_cutlass.conv_ncdhw(probe, w16, b16, r, cfg), _finish_cl(yp, b16, r))
        del probe, rp, yp
    except Exception as e:  # noqa: BLE001  (no build / launch: main's path)
        print(f"praxis vae cutlass conv: {key} not kept ({e!r})"[:300], flush=True)
        ok = False
    if ok:
        plans[key] = cfg
    return ref


# Idea 228 (branch 153's fold, re-implemented): where conv2's residual is a 1x1x1 shortcut's GEMM output + its bias
# (``_Biased``: up blocks 2 / 3 resnet 0) and conv2 runs the CUTLASS kernel, the kernel's epilogue forms the residual
# fp16(g + rb[n]) as it loads (conv_ncdhw_rb: __fadd_rn, RN, no contraction) instead of a separate materialize pass.
# Kept per conv and plan key ((buffer key, 'rb')) only where its first sight is torch.equal with main's served path
# (materialize + the CUTLASS kernel) on the input itself and on a seeded probe (g, rb, buffer); else main's path.
# PRAXIS_VAE_CUTLASS_RB (settings; default off) or CUTLASS_RB (a module override for A/B) turns it on.
CUTLASS_RB: bool | None = None
_CUTLASS_RB = "_praxis_cutlass_rb"   # per conv: {(buffer key, 'rb'): kept (bool)}


def _cutlass_rb_on() -> bool:
    if CUTLASS_RB is not None:
        return CUTLASS_RB
    from ..runtime import settings as _praxis_settings
    return bool(getattr(_praxis_settings, "PRAXIS_VAE_CUTLASS_RB", False))


def _cutlass_rb(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: "_Biased", cfg: int,
                key) -> Tensor | None:
    """conv2's NCDHW output with the shortcut's bias folded into the epilogue where kept at this plan key, else None
    (the caller's materialize + CUTLASS path). At the key's first sight: decided here (main's output returned)."""
    from . import vae_cutlass
    g, rb = residual.g, residual.b16
    if not (g.dtype == torch.float16 and rb.dtype == torch.float16 and g.is_contiguous() and rb.is_contiguous()
            and rb.numel() == w16.shape[0]):
        return None
    plans = getattr(conv, _CUTLASS_RB, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _CUTLASS_RB, plans)
    rk = (key, "rb")
    ok = plans.get(rk)
    if ok:
        return vae_cutlass.conv_ncdhw_rb(buf, w16, b16, g, rb, cfg)
    if ok is False:
        return None
    plans[rk] = False
    ref = vae_cutlass.conv_ncdhw(buf, w16, b16, residual.materialize(), cfg)
    if ref is None:
        return None
    try:
        good = _same(vae_cutlass.conv_ncdhw_rb(buf, w16, b16, g, rb, cfg), ref)
        gen = torch.Generator(device=buf.device).manual_seed(20261216)
        probe = torch.empty_like(buf, memory_format=torch.channels_last_3d)
        probe.copy_(torch.randn(buf.shape, generator=gen, device=buf.device, dtype=torch.float32))
        gp = torch.randn(g.shape, generator=gen, device=buf.device, dtype=torch.float32).to(torch.float16)
        rbp = torch.randn(rb.shape, generator=gen, device=buf.device, dtype=torch.float32).to(torch.float16)
        good = good and _same(vae_cutlass.conv_ncdhw_rb(probe, w16, b16, gp, rbp, cfg),
                              vae_cutlass.conv_ncdhw(probe, w16, b16, gp + rbp.view(1, -1, 1, 1, 1), cfg))
        del probe, gp, rbp
    except Exception as e:  # noqa: BLE001  (no build / launch: main's path)
        print(f"praxis vae cutlass rb fold: {key} not kept ({e!r})"[:300], flush=True)
        good = False
    plans[rk] = bool(good)
    return ref


def cutlass_rb_report(model: nn.Module) -> dict:
    """The rb-fold plans: {buffer key: [kept count, refused count]}."""
    out: dict = {}
    for m in model.modules():
        for (key, _), ok in (getattr(m, _CUTLASS_RB, None) or {}).items():
            name = str(list(key)) if isinstance(key[0], int) else f"{list(key[0])}@{key[1][1]}"
            row = out.setdefault(name, [0, 0])
            row[0 if ok else 1] += 1
    return out


def cutlass_report(model: nn.Module) -> dict:
    """The CUTLASS conv plans of a VAE's convs: {buffer shape: [kept config ids, convs on main's path]}; a ring
    window's plan is listed as ``shape@storage offset``."""
    out: dict = {}
    for m in model.modules():
        for key, cfg in (getattr(m, _CUTLASS, None) or {}).items():
            name = str(list(key)) if isinstance(key[0], int) else f"{list(key[0])}@{key[1][1]}"
            row = out.setdefault(name, {"kept": [], "main": 0})
            if cfg is None:
                row["main"] += 1
            else:
                row["kept"].append(cfg)
    return out


# CUTLASS encoder convs (idea 159, kernels/vae_cutlass.py ENC_PLANS): at the later / video call's 4-frame chunk
# shapes of conv_in, down block 0 (160 -> 160) and down block 1 (160 / 320 -> 320) the conv runs as stock CUTLASS
# K-tile-matched launches over Cout parts (exact tiles; cudnn pads Cout 160 / 320 to its N tiles), writing main's
# channels-last y (then main's hand-off / _finish_cl) or, at conv_in and down block 0's conv2, the finished NCDHW
# tensor (bias, residual) with _to_ncdhw's roundings. Each conv decides once per (buffer shape, ring-window layout,
# site) at its first sight (the model's warmup; main's path serves that call): kept only if torch.equal with main's
# conv (its pinned split where main has one) on the input itself and on a seeded probe of its shape (with and
# without the residual); else, or where the kernel does not build, main's path. Gated with the decoder's CUTLASS
# conv (PRAXIS_VAE_CUTLASS_CONV); CUTLASS_ENC overrides it for the encoder (A/B).
CUTLASS_ENC: bool | None = None
_CUTLASS_ENC = "_praxis_cutlass_enc"   # per conv: {(buffer key, site): (epilogue, parts) kept, or None (main's)}


def _cutlass_enc_on() -> bool:
    return CUTLASS_ENC if CUTLASS_ENC is not None else _cutlass_on()


def _enc_main_y(conv: nn.Module, buf: Tensor, w16: Tensor) -> Tensor:
    """Main's channels-last conv output (no bias) here: its split-Cout plan where it keeps one, else F.conv3d."""
    split = _split_plan(conv, buf) if SPLIT_COUT else None
    if split is not None:
        return split(buf, w16)
    return F.conv3d(buf, w16, None, conv.stride, conv.padding, conv.dilation, conv.groups)


def _enc_out(plan, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None,
             raw: bool) -> Tensor | _Raw | None:
    from . import vae_cutlass
    epi, parts = plan
    if epi == "ncdhw":
        return vae_cutlass.conv_ncdhw_parts(buf, w16, b16, residual, parts)
    y = vae_cutlass.conv_ndhwc_parts(buf, w16, parts)
    if y is None:
        return None
    return _raw_out(y, b16) if raw and residual is None else _finish_cl(y, b16, residual)


def _enc_check(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None, plan) -> bool:
    """Whether the plan gives main's bits on ``buf`` (+ ``residual``) and on a seeded probe of its shape: the
    channels-last y (``ndhwc``) or the finished NCDHW tensor with and without the residual (``ncdhw``)."""
    from . import vae_cutlass
    epi, parts = plan
    g = torch.Generator(device=buf.device).manual_seed(20261215)
    probe = torch.empty_like(buf, memory_format=torch.channels_last_3d)
    probe.copy_(torch.randn(buf.shape, generator=g, device=buf.device, dtype=torch.float32))
    rp = None
    if residual is not None:   # the residual's own layout
        rp = torch.empty_strided(residual.shape, residual.stride(), device=buf.device, dtype=torch.float16)
        rp.copy_(torch.randn(residual.shape, generator=g, device=buf.device, dtype=torch.float32))
    ok = True
    for x, r in ((buf, residual), (probe, rp)):
        if epi == "ndhwc":
            ok = ok and _same(vae_cutlass.conv_ndhwc_parts(x, w16, parts), _enc_main_y(conv, x, w16))
        else:
            y = _enc_main_y(conv, x, w16)
            for rr in ((r, None) if r is not None else (None,)):
                ok = ok and _same(vae_cutlass.conv_ncdhw_parts(x, w16, b16, rr, parts), _finish_cl(y, b16, rr))
    return bool(ok)


def _cutlass_enc(conv: nn.Module, buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None,
                 raw: bool) -> Tensor | _Raw | None:
    """The conv's output (as :func:`_conv_cl_main` returns it) from the CUTLASS parts where this conv kept a plan at
    this buffer key and site, else None (main's path). At a key's first sight: decided here, None returned."""
    if (tuple(conv.stride) != (1, 1, 1) or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1
            or not _cutlass_fusable(buf, w16, b16, residual)):
        return None
    from . import vae_cutlass
    site = "raw" if raw and residual is None else "finish"
    plan = vae_cutlass.enc_plan_for(buf, w16, site)
    if plan is None:
        return None
    plans = getattr(conv, _CUTLASS_ENC, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _CUTLASS_ENC, plans)
    lay = _layout(buf)
    # a ring window (PRAXIS_VAE_RING): decided at its own (shape, strides, storage offset)
    key = (tuple(buf.shape) if lay is None else (tuple(buf.shape), lay), site)
    if key in plans:
        kept = plans[key]
        return None if kept is None else _enc_out(kept, buf, w16, b16, residual, raw)
    plans[key] = None
    try:
        ok = _enc_check(conv, buf, w16, b16, residual, plan)
    except Exception as e:  # noqa: BLE001  (no build / launch: main's path)
        print(f"praxis vae cutlass encoder conv: {key} not kept ({e!r})"[:300], flush=True)
        ok = False
    if ok:
        plans[key] = plan
    else:
        print(f"praxis vae cutlass encoder conv: {list(buf.shape)} {site} not bitwise main's: main's path", flush=True)
    return None


def cutlass_enc_report(model: nn.Module) -> dict:
    """The encoder CUTLASS plans: {"buffer shape[@storage offset] site": {"kept": convs, "main": convs}}."""
    out: dict = {}
    for m in model.modules():
        for (bk, site), plan in (getattr(m, _CUTLASS_ENC, None) or {}).items():
            name = (str(list(bk)) if isinstance(bk[0], int) else f"{list(bk[0])}@{bk[1][1]}") + f" {site}"
            row = out.setdefault(name, {"kept": 0, "main": 0})
            row["kept" if plan is not None else "main"] += 1
    return out


# Split Cout (idea 78): cudnn's precompiled xmma tiles pad the encoder's Cout 320 (down block 1, 56x208, run once per
# 4-frame chunk and on the first frame) to 3 N128 tiles (384, 83% useful). Two convs over output-channel slices of
# the one channels-last output (cudnn_pin.SplitPinnedConv), [0:256] and [256:320], each a pinned engine-22 config
# with the K chunk of main's kernel there (64 for Cin 320, 32 for Cin 160), give main's bits with exact tiles: per
# key (Cin, Cout, buffer T, H, W) the parts (offset, channels, (TILE_SIZE, STAGES, IDX_MODE, TILEK)). Bitwise and
# faster at these shapes on synthetic data (S0 jobs 1431 / 1433 / 1440); each conv keeps one only where its first
# sight of the shape shows it bitwise main's on a seeded probe and on the input itself (decided in the model's
# warmup), and the channels-last guard in ``_conv`` then checks the conv's output against main's NCDHW path too.
SPLIT_COUT = True
_SPLIT_COUT = {
    (320, 320, 6, 58, 210): ((0, 256, (0, 2, 0, 1)), (256, 64, (1, 2, 1, 1))),
    (320, 320, 3, 58, 210): ((0, 256, (0, 2, 0, 1)), (256, 64, (1, 2, 1, 1))),
    (160, 320, 6, 58, 210): ((0, 256, (6, 2, 1, 0)), (256, 64, (4, 2, 1, 0))),
}
_SPLIT = "_praxis_split_cout"   # per conv: {input shape: cudnn_pin.SplitPinnedConv, or False}


def _split_plan(conv: nn.Module, buf: Tensor):
    plans = getattr(conv, _SPLIT, None)
    return (plans.get(tuple(buf.shape)) or None) if plans else None


def _decide_split(conv: nn.Module, buf: Tensor, w16: Tensor) -> None:
    """At a conv's first sight of an input shape: build the split-Cout plan of ``_SPLIT_COUT`` there, if any, and keep
    it only if bitwise ``F.conv3d`` on the channels-last buffer (main's channels-last conv) on a seeded probe and on
    ``buf``. Plans are built here (the model's warmup), never on the served path."""
    plans = getattr(conv, _SPLIT, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _SPLIT, plans)
    key = tuple(buf.shape)
    if key in plans:
        return
    plans[key] = False
    spec = _SPLIT_COUT.get((buf.shape[1], w16.shape[0]) + key[2:]) if SPLIT_COUT and buf.shape[0] == 1 else None
    if spec is None or tuple(w16.shape[2:]) != (3, 3, 3) or tuple(conv.stride) != (1, 1, 1) or conv.groups != 1:
        return
    from . import cudnn_pin
    if not cudnn_pin.available():
        return
    try:
        shape = list(buf.shape)
        split = cudnn_pin.SplitPinnedConv(shape, w16, [(o, p, cudnn_pin.xmma_config(shape, w16, *k))
                                                       for o, p, k in spec], buf.device)
        g = torch.Generator(device=buf.device).manual_seed(20261215)
        probe = torch.randn(buf.shape, generator=g, device=buf.device, dtype=torch.float32).to(torch.float16)
        probe = probe.contiguous(memory_format=torch.channels_last_3d)
        ok = all(torch.equal(split(b, w16), F.conv3d(b, w16, None, conv.stride, conv.padding, conv.dilation, 1))
                 for b in (probe, buf))
    except Exception:  # noqa: BLE001  (no frontend support for a config: main's conv)
        ok = False
    plans[key] = split if ok else False


def _finish_cl(y: Tensor, b16: Tensor, residual: Tensor | None) -> Tensor | None:
    """A channels-last conv output (no bias) to NCDHW with the bias (and residual) added; None if not one."""
    if y.dtype != torch.float16 or y.shape[0] != 1 or not y.is_contiguous(memory_format=torch.channels_last_3d):
        return None
    _, C, T, H, W = y.shape
    out = torch.empty(y.shape, device=y.device, dtype=torch.float16)
    M = T * H * W
    grid = (triton.cdiv(M, 64), triton.cdiv(C, 64))
    if isinstance(residual, _Biased):
        if residual.a is None and residual.fusable(y):   # the shortcut's bias add formed in the epilogue
            _TO_NCDHW_RB(grid, (y, b16, residual.g, residual.b16, out, M, C), (64, 64))   # (main's add_, x + h)
            return out
        residual = residual.materialize()
    fuse = residual is not None and (residual.dtype == torch.float16 and residual.is_contiguous()
                                     and tuple(residual.shape) == tuple(y.shape))
    _TO_NCDHW(grid, (y, b16, residual if fuse else out, out, M, C), (fuse, 64, 64))
    if residual is not None and not fuse:
        out = out + residual   # main's ``x + h`` on main's (contiguous) conv output
    return out


# ---- the 1-tap conv of a pass's first chunk / latent (cache None): its two cache frames are zeros ----
#
# A 3x3x3 causal conv over [0, 0, frame] multiplies 2/3 of its K = 27 * Cin products by exact zeros. Where cudnn
# walks the real tap's (r, s, c) products in the same k-groups for the 1-tap problem as for the 3-tap one, the fp32
# sums are the same (adding a zero product leaves an fp32 accumulator unchanged); where it splits K or picks
# another tile walk they are not. So each conv decides once per buffer shape, at its first sight (the model's
# warmup), on the real input and a seeded random probe: the conv3d form (frame 2 with the weight's last temporal
# tap) or the conv2d form (the frame's channels-last view, the 3x3 tap as an NHWC Conv2d weight), each after the
# same epilogue, kept only if torch.equal with main's path; else main's 3-tap conv. The buffer is unchanged
# (frames 0..1 zeros: the next pass's cache is its last two frames [0, frame]); the derived 1-tap weight is
# a plain attribute, kept only where the guard keeps that form.

_TAP1 = True                        # off: main's 3-tap conv on every first pass (for A/B)
_TAP1_PLANS = "_praxis_tap1"        # per conv: {buffer shape: (form, derived weight) | None (main's conv)}
_TAP1_FORMS = ("conv3d", "conv2d")  # tried in this order (conv3d is the faster where both are bitwise)


_TAP1_W = "_praxis_tap1_w"          # per conv: {form: the derived 1-tap fp16 weight} (one per form)


def _tap1_weight(conv: nn.Module, w16: Tensor, form: str) -> Tensor:
    ws = getattr(conv, _TAP1_W, None)
    if ws is None:
        ws = {}
        object.__setattr__(conv, _TAP1_W, ws)
    w1 = ws.get(form)
    if w1 is None or w1.shape[1] != w16.shape[1]:
        if form == "conv3d":
            w1 = w16[:, :, CACHE_T:].contiguous(memory_format=torch.channels_last_3d)
        else:
            w1 = w16[:, :, CACHE_T].contiguous(memory_format=torch.channels_last)
    return w1


def _tap1_keep(conv: nn.Module, form: str, w1: Tensor) -> None:
    getattr(conv, _TAP1_W)[form] = w1


def _tap1_conv(buf: Tensor, form: str, w1: Tensor, pin=None) -> Tensor:
    """The conv's channels-last output (no bias) on the buffer's data frame alone."""
    if form == "pinned":
        return pin(buf[:, :, CACHE_T:], w1)
    if form == "conv3d":
        return F.conv3d(buf[:, :, CACHE_T:], w1)
    return F.conv2d(buf[:, :, CACHE_T], w1).unsqueeze(2)


# Idea 178 (PRAXIS_VAE_PIN_TAP1): where neither 1-tap form is bitwise main's 3-tap conv (down block 2 at 28x104: main's
# cudnn pick there is a serial split-K config, engine 23, whose K slices add the two zero cache taps' exact zeros
# before the real tap), the 1-tap problem on the same engine and knobs (the K walk of the real tap unchanged: its
# slices accumulate in order into one fp32 sum) gives main's bits on a third of the K and with fewer CTAs per
# output tile. Per key (Cin, Cout, H + 2, W + 2): (engine, knobs) at the 1-tap shape [1, Cin, 1, H + 2, W + 2] with
# the derived conv3d weight. Chosen offline (experiments/czeo/tap1pin178/s0b.py, job 2454: torch.equal with main's
# served conv on the real activation and two seeded zero-cache probes; raw conv ms main -> pinned): 320 -> 640
# 0.571 -> 0.056, 640 -> 640 0.211 -> 0.084. Each conv keeps one only through _tap1_decide's first-sight check (the
# buffer itself and a seeded probe, torch.equal with main's conv after the same epilogue); else the existing forms
# follow, then main's 3-tap conv. Off by default (__init__.py); the served profile sets it. Read at the first sight.
_PIN_TAP1 = {
    (320, 640, 30, 106): (23, {"TILE_SIZE": 0, "STAGES": 2, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0,
                               "SPLIT_K_SLC": 64, "SPLIT_K_BUF": -1, "REDUCTION_MODE": 0}),
    (640, 640, 30, 106): (23, {"TILE_SIZE": 0, "STAGES": 2, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0,
                               "SPLIT_K_SLC": 214, "SPLIT_K_BUF": 2, "REDUCTION_MODE": 0}),
}


def _pin_tap1_on() -> bool:
    return bool(getattr(_praxis_settings, "PRAXIS_VAE_PIN_TAP1", False))


def _pin_tap1(buf: Tensor, w1: Tensor):
    """The table's pinned 1-tap conv for this buffer (None where there is no entry, the switch is off or it does
    not build)."""
    _, C, _, Hp, Wp = buf.shape
    spec = _PIN_TAP1.get((C, w1.shape[0], Hp, Wp)) if _pin_tap1_on() else None
    if spec is None:
        return None
    from . import cudnn_pin
    if not cudnn_pin.available():
        return None
    try:
        shape = [1, C, 1, Hp, Wp]
        return cudnn_pin.PinnedConv(shape, w1, cudnn_pin.named_config(shape, w1, *spec), buf.device)
    except Exception as e:  # noqa: BLE001  (no frontend support for the config: main's path)
        print(f"praxis vae pin_tap1: {tuple(buf.shape)} not built ({e!r})"[:300], flush=True)
        return None


def _tap1_out(y: Tensor, b16: Tensor, residual: Tensor | None, raw: bool) -> Tensor | _Raw | None:
    if raw and residual is None:
        out = _raw_out(y, b16)
        if out is not None:
            return out
    return _finish_cl(y, b16, residual)


def _as_tensor(out) -> Tensor | None:
    return out.materialize() if isinstance(out, _Raw) else out


def _same(a: Tensor | None, b: Tensor | None) -> bool:
    return bool(a is not None and b is not None and a.dtype == b.dtype and a.shape == b.shape
                and a.stride() == b.stride() and torch.equal(a, b))


def _tap1_decide(conv: nn.Module, buf: Tensor, residual: Tensor | None, main: Tensor) -> tuple | None:
    """The first form whose output is torch.equal with main's on ``buf`` (+ ``residual``; ``main`` its output)
    and on a seeded random probe of the buffer's shape (zero cache frames and border), or None."""
    w16, b16 = _fp16_params(conv, buf.shape[1])
    if b16 is None:
        return None
    _, C, _, Hp, Wp = buf.shape
    g = torch.Generator(device=buf.device).manual_seed(20261215)
    probe = torch.zeros_like(buf, memory_format=torch.channels_last_3d)
    probe[:, :, CACHE_T:, 1:-1, 1:-1].copy_(
        torch.randn((1, C, 1, Hp - 2, Wp - 2), generator=g, device=buf.device, dtype=torch.float32))
    ref = _as_tensor(_conv(conv, probe, None, False))
    w3 = _tap1_weight(conv, w16, "conv3d")
    pin = _pin_tap1(buf, w3)
    if pin is not None:   # idea 178: the table's config first (kept only where bitwise main's)
        try:
            got = _as_tensor(_tap1_out(_tap1_conv(buf, "pinned", w3, pin), b16, residual, False))
            gotp = _tap1_out(_tap1_conv(probe, "pinned", w3, pin), b16, None, False)
            if _same(got, main) and _same(gotp, ref):
                _tap1_keep(conv, "conv3d", w3)
                return "pinned", w3, pin
            print(f"praxis vae pin_tap1: {tuple(buf.shape)} not kept (not bitwise main's conv)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"praxis vae pin_tap1: {tuple(buf.shape)} not kept ({e!r})"[:300], flush=True)
    for form in _TAP1_FORMS:
        try:
            w1 = _tap1_weight(conv, w16, form)
            got = _as_tensor(_tap1_out(_tap1_conv(buf, form, w1), b16, residual, False))
            gotp = _tap1_out(_tap1_conv(probe, form, w1), b16, None, False)
        except Exception:  # noqa: BLE001
            continue
        if _same(got, main) and _same(gotp, ref):
            _tap1_keep(conv, form, w1)
            return form, w1
    return None


def _tap1(conv: nn.Module, buf: Tensor, residual: Tensor | None, raw: bool) -> Tensor | _Raw | None:
    """The conv on a zero-cache 1-frame buffer: the decided 1-tap form, or None (main's 3-tap conv). At a buffer
    shape's first sight main's conv runs (its output returned) and the forms are decided against it."""
    if (tuple(conv.stride) != (1, 1, 1) or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1
            or buf.shape[0] != 1 or not buf.is_contiguous(memory_format=torch.channels_last_3d)):
        return None
    plans = getattr(conv, _TAP1_PLANS, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _TAP1_PLANS, plans)
    key = tuple(buf.shape)
    if key not in plans:
        out = _conv(conv, buf, residual, raw)
        plans[key] = _tap1_decide(conv, buf, residual, _as_tensor(out))
        return out
    plan = plans[key]
    if plan is None:
        return None
    return _tap1_out(_tap1_conv(buf, plan[0], plan[1], plan[2] if len(plan) > 2 else None),
                     _fp16_params(conv, buf.shape[1])[1], residual, raw)


def tap1_report(model: nn.Module) -> dict:
    """The 1-tap plans of a VAE's convs: shapes kept per form, shapes on main's conv, derived weight bytes, and the
    pinned table's kept plans (idea 178: buffer shape -> config)."""
    kept, off, nbytes, pinned = {}, 0, 0, {}
    for m in model.modules():
        for key, plan in (getattr(m, _TAP1_PLANS, None) or {}).items():
            if plan is None:
                off += 1
            else:
                kept[plan[0]] = kept.get(plan[0], 0) + 1
                if plan[0] == "pinned":
                    pinned.setdefault(str(list(key)), []).append(plan[2].name)
        for w1 in (getattr(m, _TAP1_W, None) or {}).values():
            nbytes += w1.numel() * w1.element_size()
    return {"kept": kept, "main": off, "weight_bytes": nbytes, "pinned": pinned,
            "pin_table": {str(k): v[0] for k, v in _PIN_TAP1.items()} if _pin_tap1_on() else {}}


# ---- the decoder's resample path: WanResample (upsample3d / upsample2d) + DupUp3D shortcut + their add ----
#
# Main (diffusers under fp16 autocast): time_conv (a (3,1,1) causal conv, its bf16 weight cast to fp16 per call)
# -> reshape / stack interleaving its two channel halves into frames -> permute + reshape to (b*t, c, h, w) (a
# copy) -> WanUpsample (nearest-exact x2 on an fp32 copy, cast back) -> Conv2d (weight cast per call, cudnn
# transposes input, weight and output) -> a permuted (b, c', t, H, W) view; then ``x + DupUp3D(x_copy)`` (a
# repeat_interleave + permute copy, then the fp16 add). Here: time_conv runs channels-last on an NDHWC buffer
# (cache frames + x) with its fp16 weight derived once; one gather writes the Conv2d's NHWC fp16 input straight
# from time_conv's output (adding its bias, rounded to fp16 as torch's add) or from x (upsample2d / the 'Rep'
# latent): nearest-exact at scale 2 reads source pixel dst // 2, and the upsample is a copy (fp16 -> fp32 ->
# fp16 is exact); the Conv2d runs channels-last on its derived fp16 weight; one kernel adds its bias, then
# DupUp3D(x_copy) gathered by index, writing main's sum with main's strides. Each conv keeps its channels-last
# path only where the first sight of an input shape shows it bitwise main's (as ``_conv``); otherwise main's
# conv runs and the gathers take its biased output.


@triton.jit(do_not_specialize=["S", "H", "W", "sxt", "sxh"])
def _up_gather_kernel(x_ptr, b_ptr, o_ptr, C, S, H, W, sxc, sxt, sxh, sxw, HAS_BIAS: tl.constexpr,
                      BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr):
    """o[n, :, Y, X] (NHWC, [S*T, C, 2H, 2W]) = x[0, s*C + c, n // S, Y // 2, X // 2] (+ b[s*C + c], fp32 add
    rounded to fp16), s = n % S: time_conv's interleave (S = 2) and the nearest-exact x2 upsample. One program
    loads a [BLOCK_W, BLOCK_C] tile of source row (n, y) and stores it to its 2 x 2 output pixels (stores along
    c); the unit source strides (c for a channels-last time_conv output, w for NCDHW x) are specialized."""
    pid = tl.program_id(0)                       # n * H + y (source row)
    ys = pid % H
    n = pid // H
    ti = (n // S).to(tl.int64)
    s = n % S
    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)[:, None]
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    mask = (w < W) & (c < C)
    ch = s * C + c
    v = tl.load(x_ptr + ch.to(tl.int64) * sxc + ti * sxt + ys.to(tl.int64) * sxh + w.to(tl.int64) * sxw,
                mask=mask, other=0.0)
    if HAS_BIAS:
        b = tl.load(b_ptr + ch, mask=c < C, other=0.0)
        v = (v.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
    v = v.to(tl.float16)
    row = (n.to(tl.int64) * (2 * H) + 2 * ys) * (2 * W)     # output pixel (n, 2y, 0)
    dst = (row + 2 * w) * C + c
    tl.store(o_ptr + dst, v, mask=mask)
    tl.store(o_ptr + dst + C, v, mask=mask)
    tl.store(o_ptr + dst + 2 * W * C, v, mask=mask)
    tl.store(o_ptr + dst + 2 * W * C + C, v, mask=mask)


@triton.jit(do_not_specialize=["H", "W", "syn", "syh", "son", "soh", "srt", "srh", "R", "FT", "T0"])
def _up_out_kernel(y_ptr, b_ptr, r_ptr, o_ptr, C, H, W, syn, syc, syh, syw, son, soc, soh, sow,
                   src, srt, srh, srw, R, FT, T0, HAS_BIAS: tl.constexpr, HAS_RES: tl.constexpr,
                   BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    """o[0, c, n, Y, X] = y[n, c, Y, X] (+ b[c]) (+ DupUp3D(r)[0, c, n, Y, X]), each add in fp32 rounded to fp16
    (torch's fp16 adds): the Conv2d's bias, the upsampler's output and ``x + avg_shortcut(x_copy)``.

    DupUp3D at spatial factor 2 (repeat_interleave(R) over channels, then channel j = ((c*FT + a)*2 + p)*2 + q
    moved to frame t*FT + a, pixel (2y + p, 2x + q)) reads r[0, j // R, tt // FT, Y // 2, X // 2] with tt = n + T0
    (T0 = FT - 1 on the first chunk, which drops the first FT - 1 frames). One program covers output row (n, Y),
    BLOCK_C channels and 2 * BLOCK_W pixels: the shortcut's two source tiles (q = 0, 1; loads along w) are
    interleaved along X; y loads along c (channels-last); stores along X (main's layout)."""
    pid = tl.program_id(0)                       # n * H + Y
    Y = pid % H
    n = (pid // H).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)[:, None]
    w0 = tl.program_id(2) * BLOCK_W
    X = 2 * w0 + tl.arange(0, 2 * BLOCK_W)[None, :]
    mask = (c < C) & (X < W)
    c64 = c.to(tl.int64)
    X64 = X.to(tl.int64)
    y = tl.load(y_ptr + n * syn + c64 * syc + Y.to(tl.int64) * syh + X64 * syw, mask=mask, other=0.0)
    if HAS_BIAS:
        b = tl.load(b_ptr + c, mask=c < C, other=0.0)
        y = (y.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
    if HAS_RES:
        tt = n + T0
        j0 = ((c64 * FT + tt % FT) * 2 + Y % 2) * 2
        w = w0 + tl.arange(0, BLOCK_W)[None, :]
        mr = (c < C) & (2 * w < W)
        base = (tt // FT) * srt + (Y // 2).to(tl.int64) * srh + w.to(tl.int64) * srw
        r0 = tl.load(r_ptr + (j0 // R) * src + base, mask=mr, other=0.0)
        r1 = tl.load(r_ptr + ((j0 + 1) // R) * src + base, mask=mr, other=0.0)
        r = tl.interleave(r0, r1)                # [BLOCK_C, 2 * BLOCK_W]: pixel 2w + q
        y = (y.to(tl.float32) + r.to(tl.float32)).to(tl.float16)
    tl.store(o_ptr + c64 * soc + n * son + Y.to(tl.int64) * soh + X64 * sow, y.to(tl.float16), mask=mask)


_UP_GATHER = FastKernel(_up_gather_kernel, "ppp iiii iiii", num_warps=4, enable_fp_fusion=False)
_UP_OUT = FastKernel(_up_out_kernel, "pppp iii iiii iiii iiii iii", num_warps=4, enable_fp_fusion=False)


def _checked_of(conv: nn.Module) -> dict:
    checked = getattr(conv, _CHECKED, None)
    if checked is None:
        checked = {}
        object.__setattr__(conv, _CHECKED, checked)
    return checked


def _time_conv(conv: nn.Module, x: Tensor, cache: Tensor | None) -> tuple[Tensor, Tensor | None, Tensor]:
    """WanResample's time_conv (a (3,1,1) causal conv) on ``x`` after ``cache`` (None: the zero frames the 'Rep'
    state's F.pad gives): (its output, the fp16 bias still to add or None when added), and the next cache (the
    last CACHE_T frames of cache + x, main's ``cache_x`` in every state)."""
    if (tuple(conv.kernel_size) != (3, 1, 1) or tuple(conv._padding) != (0, 0, 0, 0, 2, 0)
            or tuple(conv.padding) != (0, 0, 0) or tuple(conv.stride) != (1, 1, 1)
            or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1):
        raise ValueError("fused VAE time_conv expects a (3,1,1) causal conv")
    _, C, T, H, W = x.shape
    buf = torch.empty((1, C, T + CACHE_T, H, W), device=x.device, dtype=torch.float16,
                      memory_format=torch.channels_last_3d)
    if cache is None:
        buf[:, :, :CACHE_T].zero_()
    else:
        buf[:, :, :CACHE_T].copy_(cache)
    buf[:, :, CACHE_T:].copy_(x)
    nxt = buf[:, :, -CACHE_T:].clone()
    w16, b16 = _fp16_params(conv)
    checked = _checked_of(conv)
    key = tuple(buf.shape)
    ok = checked.get(key)
    if ok is False or b16 is None:
        return F.conv3d(buf.contiguous(), w16.contiguous(), b16), None, nxt
    y = F.conv3d(buf, w16, None)
    if ok is None:
        ref = F.conv3d(buf.contiguous(), w16.contiguous(), b16)
        checked[key] = bool(y.dtype == torch.float16 and y.is_contiguous(memory_format=torch.channels_last_3d)
                            and torch.equal(ref, y + b16.view(1, -1, 1, 1, 1)))
        return ref, None, nxt
    return y, b16, nxt


def _resample_conv(conv: nn.Module, inp: Tensor) -> tuple[Tensor, Tensor | None]:
    """The resample Conv2d (3x3, padding 1) on its NHWC fp16 input: (output, the fp16 bias still to add or None)."""
    w16, b16 = _fp16_params(conv)
    args = (conv.stride, conv.padding, conv.dilation, conv.groups)
    checked = _checked_of(conv)
    key = tuple(inp.shape)
    ok = checked.get(key)
    if ok is False or b16 is None:
        return F.conv2d(inp.contiguous(), w16.contiguous(), b16, *args), None
    y = F.conv2d(inp, w16, None, *args)
    if ok is None:
        ref = F.conv2d(inp.contiguous(), w16.contiguous(), b16, *args)
        checked[key] = bool(y.dtype == torch.float16 and y.is_contiguous(memory_format=torch.channels_last)
                            and torch.equal(ref, y + b16.view(1, -1, 1, 1)))
        return ref, None
    return y, b16


_ADD_STRIDES: dict = {}


def _add_strides(shape: tuple, stride: tuple) -> tuple:
    """The strides torch gives ``a + b`` for ``a`` of these strides and ``b`` contiguous (host only, meta tensors)."""
    key = (shape, stride)
    got = _ADD_STRIDES.get(key)
    if got is None:
        a = torch.empty_strided(shape, stride, device="meta", dtype=torch.float16)
        got = _ADD_STRIDES[key] = tuple((a + torch.empty(shape, device="meta", dtype=torch.float16)).stride())
    return got


def _upsample_fusable(ups, avg, x: Tensor, x_copy: Tensor) -> bool:
    from diffusers.models.autoencoders.autoencoder_kl_wan import DupUp3D, WanUpsample
    if ups.mode not in ("upsample2d", "upsample3d") or x.dtype != torch.float16 or x.dim() != 5 or x.shape[0] != 1:
        return False
    up, conv = ups.resample[0], ups.resample[1]
    if not (isinstance(up, WanUpsample) and up.mode == "nearest-exact" and up.size is None
            and tuple(float(s) for s in up.scale_factor) == (2.0, 2.0) and isinstance(conv, nn.Conv2d)
            and tuple(conv.kernel_size) == (3, 3) and tuple(conv.padding) == (1, 1) and tuple(conv.stride) == (1, 1)
            and tuple(conv.dilation) == (1, 1) and conv.groups == 1 and conv.padding_mode == "zeros"
            and conv.in_channels == x.shape[1]):
        return False
    if avg is None:
        return True
    return (isinstance(avg, DupUp3D) and x_copy.dtype == torch.float16 and x_copy.dim() == 5
            and x_copy.shape[0] == 1 and x_copy.shape[1] == avg.in_channels and avg.out_channels == conv.out_channels
            and avg.factor_s == 2)


def _upsample(up, x: Tensor, x_copy: Tensor, cache: list, idx: list, first_chunk: bool) -> Tensor:
    """``x = up.upsampler(x, feat_cache=cache, feat_idx=idx)`` then ``x + up.avg_shortcut(x_copy, first_chunk)``
    (when the block has one): main's values and strides, the same cache protocol."""
    ups, avg = up.upsampler, up.avg_shortcut
    if not _upsample_fusable(ups, avg, x, x_copy):
        x = ups(x, feat_cache=cache, feat_idx=idx)
        return x if avg is None else x + avg(x_copy, first_chunk=first_chunk)
    _, C, T, H, W = x.shape
    src, bias, S = x, None, 1
    if ups.mode == "upsample3d":
        i = idx[0]
        idx[0] += 1
        if cache[i] is None:
            cache[i] = "Rep"                       # the first latent: no time_conv, its frames as they are
        else:
            prev = None if isinstance(cache[i], str) else cache[i]
            src, bias, cache[i] = _time_conv(ups.time_conv, x, prev)
            S = 2
    N = S * T
    inp = torch.empty((N, C, 2 * H, 2 * W), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    bw, bc = 32, min(64, triton.next_power_of_2(C))
    _UP_GATHER((N * H, triton.cdiv(W, bw), triton.cdiv(C, bc)),
               (src, src if bias is None else bias, inp, C, S, H, W, src.stride(1), src.stride(2), src.stride(3),
                src.stride(4)), (bias is not None, bw, bc))
    y, b2 = _resample_conv(ups.resample[1], inp)
    _, Co, Ho, Wo = y.shape
    shape = (1, Co, N, Ho, Wo)
    stride = (N * Co * Ho * Wo, Ho * Wo, Co * Ho * Wo, Wo, 1)   # main's view(b, t, c', H, W).permute(0, 2, 1, 3, 4)
    r, rs, R, FT, T0 = y, (0, 0, 0, 0), 1, 1, 0
    if avg is not None:
        FT = avg.factor_t
        T0 = FT - 1 if first_chunk else 0
        if (x_copy.shape[2] * FT - T0 != N or x_copy.shape[3] * 2 != Ho or x_copy.shape[4] * 2 != Wo):
            raise ValueError(f"fused VAE: DupUp3D of {tuple(x_copy.shape)} does not match {shape}")
        stride = _add_strides(shape, stride)
        r, rs, R = x_copy, tuple(x_copy.stride()[1:]), avg.repeats
    out = torch.empty_strided(shape, stride, device=x.device, dtype=torch.float16)
    bw = 32
    _UP_OUT((N * Ho, triton.cdiv(Co, 64), triton.cdiv(Wo, 2 * bw)),
            (y, y if b2 is None else b2, r, out, Co, Ho, Wo, y.stride(0), y.stride(1), y.stride(2), y.stride(3),
             out.stride(2), out.stride(1), out.stride(3), out.stride(4), *rs, R, FT, T0),
            (b2 is not None, avg is not None, 64, bw))
    return out


# ---- the encoder's batched chunks: several chunks stacked along time, each op bitwise main's per-chunk pass ----


_CHUNKS = [1]                 # chunks the frame axis of the current pass holds (encode_latent's batched segments)
_BATCHED = "_praxis_batched"  # per conv: {(buffer shape, chunks): "torch" | PinnedConv | "per_chunk"}


def _chunk_bufs(buf: Tensor, n: int) -> tuple[list, int]:
    """The per-chunk padded buffers inside a batched one: chunk j's input is frames [j*tc, j*tc + tc + CACHE_T),
    its cache (the previous chunk's last CACHE_T frames) then its own frames, as main builds it per chunk."""
    tc = (buf.shape[2] - CACHE_T) // n
    if tc * n + CACHE_T != buf.shape[2]:
        raise ValueError(f"fused VAE: {buf.shape[2] - CACHE_T} frames are not {n} equal chunks")
    return [buf[:, :, j * tc: j * tc + tc + CACHE_T] for j in range(n)], tc


def _conv_per_chunk(conv: nn.Module, buf: Tensor, residual: Tensor | None, n: int) -> Tensor:
    """Main's schedule: :func:`_conv` once per chunk on its own buffer (a fresh channels-last copy, as main
    allocates it) and its slice of the residual, concatenated along time."""
    parts, tc = _chunk_bufs(buf, n)
    residual = _materialize(residual)
    outs = [_conv(conv, p.clone(memory_format=torch.channels_last_3d),
                  None if residual is None else residual[:, :, j * tc:(j + 1) * tc].contiguous())
            for j, p in enumerate(parts)]
    return torch.cat(outs, 2)


def _conv_pinned(conv: nn.Module, buf: Tensor, residual: Tensor | None, pin, raw: bool = False) -> Tensor | _Raw:
    w16, b16 = _fp16_params(conv, buf.shape[1])
    y = pin(buf, w16)
    if raw and residual is None:
        out = _raw_out(y, b16)
        if out is not None:
            return out
    return _finish_cl(y, b16, residual)


def _conv_chunked(conv: nn.Module, buf: Tensor, residual: Tensor | None, n: int,
                  raw: bool = False) -> Tensor | _Raw:
    """A conv over ``n`` chunks stacked along time, each output frame bitwise what main's per-chunk conv gives.

    The first time a conv meets a (buffer shape, n) it is decided on a seeded random probe buffer of that shape:
    (1) :func:`_conv` at the batched shape (cudnn's own pick there) if it equals the per-chunk convs bitwise;
    else (2) cudnn's per-chunk pick (engine id + knobs, ``cudnn_pin``) run at the batched shape, if bitwise
    equal; else (3) the per-chunk convs themselves. Every call returns the per-chunk result on that first sight
    (the model's warmup meets the served shapes; nothing is decided on the served path)."""
    plans = getattr(conv, _BATCHED, None)
    if plans is None:
        plans = {}
        object.__setattr__(conv, _BATCHED, plans)
    key = (tuple(buf.shape), n)
    if _pin_smallm_on():
        lay = _layout(buf)   # a ring window: decided at its own (strides, storage offset), as _CHECKED is
        if lay is not None:
            key = key + (lay,)
    how = plans.get(key)
    if how is None:
        plans[key] = _decide(conv, buf, n)
        return _conv_per_chunk(conv, buf, residual, n)
    if how == "torch":
        return _conv(conv, buf, residual, raw)
    if how == "per_chunk":
        return _conv_per_chunk(conv, buf, residual, n)
    return _conv_pinned(conv, buf, residual, how, raw)


_OPS = "_praxis_batched_ops"  # per module: {(input shape, strides, chunks, window): batched pass is bitwise}


def _op_per_chunk(fn, x: Tensor, n: int, window: int) -> Tensor:
    """Main's schedule of an op over ``n`` chunks stacked along time: chunk j's input is frames
    [j*s, j*s + s + window) (``window`` leading frames from the previous chunk, e.g. a time conv's cached frame),
    made contiguous as main's per-chunk tensors are; the outputs concatenated along time."""
    s = (x.shape[2] - window) // n
    if s * n + window != x.shape[2]:
        raise ValueError(f"fused VAE: {x.shape[2] - window} frames are not {n} equal chunks")
    return torch.cat([fn(x[:, :, j * s: j * s + s + window].contiguous()) for j in range(n)], 2)


def _op(mod: nn.Module, fn, x: Tensor, window: int = 0) -> Tensor:
    """``fn(x)`` for an op that works per frame (or per ``window``-overlapped chunk) outside the causal convs:
    one pass, or, with ``_CHUNKS[0]`` > 1 chunks in the frame axis, one pass only where that is bitwise main's
    per-chunk passes (cudnn / cuBLAS / reductions may pick another kernel or split at the batched shape). Decided
    once per (input shape, strides) on a seeded probe of the input's layout; the first sight returns the
    per-chunk result. The output is contiguous, as main's concatenated per-chunk outputs are."""
    n = _CHUNKS[0]
    if n == 1:
        return fn(x)
    plans = getattr(mod, _OPS, None)
    if plans is None:
        plans = {}
        object.__setattr__(mod, _OPS, plans)
    key = (tuple(x.shape), tuple(x.stride()), n, window)
    ok = plans.get(key)
    if ok is None:
        g = torch.Generator(device=x.device).manual_seed(20261215)
        probe = torch.empty_like(x)
        probe.copy_(torch.randn(x.shape, generator=g, device=x.device, dtype=torch.float32))
        plans[key] = bool(torch.equal(fn(probe), _op_per_chunk(fn, probe, n, window)))
        return _op_per_chunk(fn, x, n, window)
    return fn(x).contiguous() if ok else _op_per_chunk(fn, x, n, window)


def _downsample(ds: nn.Module, x: Tensor, cache: list, idx: list) -> Tensor:
    """``WanResample.forward(x, feat_cache, feat_idx)`` of an encoder downsampler; with several chunks in the
    frame axis its spatial conv and its time conv each run through :func:`_op` (the time conv's chunk windows
    start at the cached frame before each chunk)."""
    if _CHUNKS[0] == 1:
        return _resample_down(ds, x, cache, idx)
    if ds.mode == "downsample2d":
        if _ds_gather_on():   # idea 243
            return _op(ds, lambda t: _ds_gather(ds, t, lambda v: ds(v)), x)
        return _op(ds, lambda t: ds(t), x)
    if ds.mode != "downsample3d" or cache[idx[0]] is None:
        raise ValueError("fused VAE: batched encoder pass expects a downsample3d with its cache filled")
    b, c, _, h, w = x.shape

    def spatial(v: Tensor) -> Tensor:
        t = v.shape[2]
        y = ds.resample(v.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        return y.view(b, t, y.size(1), y.size(2), y.size(3)).permute(0, 2, 1, 3, 4)

    y = _op(ds.resample, spatial, x)
    i = idx[0]
    cache_x = y[:, :, -1:].clone()
    y = _op(ds.time_conv, _sc_fn(ds.time_conv, "conv"), torch.cat([cache[i][:, :, -1:], y], 2), window=1)
    cache[i] = cache_x
    idx[0] += 1
    return y


# Idea 143 (PRAXIS_VAE_PIN_SMALLM): at the small-M batched shapes (the decoder's pass A, 12 latents at 14x52; the
# encoder's folded 14x52 tail, n = 6) main pins cudnn's per-chunk pick, whose CTA tile fits the per-chunk M (728)
# and fills a fraction of the GPU at the batched M. Each output's bits come from the K walk alone (the K chunk
# TILEK, the split-K channel slices SPLIT_K_SLC and their reduction SPLIT_K_BUF / REDUCTION_MODE), not from the
# CTA tile, stages or SPECFILT: these configs keep main's K walk with the 128x128 tile (TILE_SIZE 0) or, for the
# 640 -> 96 head and the 48-channel conv_in, an unsplit K64 walk that is bitwise main's there. Per key (Cin, Cout,
# buffer T + 2, H + 2, W + 2, chunks): (engine, knobs). Chosen offline (experiments/czeo/smallm143/s0.py, jobs
# 2294 / 2300 / 2301: torch.equal with main's served conv and the per-chunk convs on the real activation, two seeded
# buffers and a ring-like strided view; raw conv ms main -> pinned at the 600 W cap): 1024 -> 1024 1.604 -> 1.274,
# 48 -> 1024 0.401 -> 0.085, 640 -> 640 0.501 -> 0.442, 640 -> 96 0.140 -> 0.088. Each conv keeps one only through
# _decide's first-sight check (a seeded probe and the input itself, torch.equal with the per-chunk convs); else
# main's pick follows. Off by default (__init__.py); the served profile sets it. Read at the first sight.
_PIN_SMALLM = {
    (1024, 1024, 14, 16, 54, 12): (23, {"TILE_SIZE": 0, "STAGES": 2, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0,
                                        "SPLIT_K_SLC": 512, "SPLIT_K_BUF": 1, "REDUCTION_MODE": 0}),
    (48, 1024, 14, 16, 54, 12): (22, {"TILE_SIZE": 0, "STAGES": 2, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0}),
    (640, 640, 8, 16, 54, 6): (23, {"TILE_SIZE": 0, "STAGES": 2, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0,
                                    "SPLIT_K_SLC": 80, "SPLIT_K_BUF": 7, "REDUCTION_MODE": 0}),
    (640, 96, 8, 16, 54, 6): (22, {"TILE_SIZE": 5, "STAGES": 3, "IDX_MODE": 0, "TILEK": 1, "SPECFILT": 0}),
}


def _pin_smallm_on() -> bool:
    return bool(getattr(_praxis_settings, "PRAXIS_VAE_PIN_SMALLM", False))


def _pin_smallm(conv: nn.Module, buf: Tensor, w16: Tensor, n: int, probe: Tensor, ref: Tensor):
    """The table's pinned conv for this (conv, buffer shape, chunks) if PRAXIS_VAE_PIN_SMALLM is on and it is
    torch.equal with the per-chunk convs on ``probe`` (``ref`` their output) and on ``buf``; else None."""
    if not _pin_smallm_on() or buf.shape[0] != 1 or tuple(w16.shape[2:]) != (3, 3, 3):
        return None
    if tuple(conv.stride) != (1, 1, 1) or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1:
        return None
    spec = _PIN_SMALLM.get((buf.shape[1], w16.shape[0]) + tuple(buf.shape[2:]) + (n,))
    if spec is None:
        return None
    from . import cudnn_pin
    try:
        shape = list(buf.shape)
        pin = cudnn_pin.PinnedConv(shape, w16, cudnn_pin.named_config(shape, w16, *spec), buf.device)
        if not torch.equal(_conv_pinned(conv, probe, None, pin), ref):
            return None
        if not torch.equal(_conv_pinned(conv, buf, None, pin), _conv_per_chunk(conv, buf, None, n)):
            return None
    except Exception as e:  # noqa: BLE001  (no frontend support for the config: main's pick)
        print(f"praxis vae pin_smallm: {tuple(buf.shape)} x{n} not kept ({e!r})"[:300], flush=True)
        return None
    pin.smallm = True   # a table config (pin_report / checks)
    return pin


def _decide(conv: nn.Module, buf: Tensor, n: int):
    from . import cudnn_pin
    g = torch.Generator(device=buf.device).manual_seed(20261215)
    probe = torch.randn(buf.shape, generator=g, device=buf.device, dtype=torch.float32).to(torch.float16)
    probe = probe.contiguous(memory_format=torch.channels_last_3d)
    ref = _conv_per_chunk(conv, probe, None, n)
    if torch.equal(_conv(conv, probe), ref):
        return "torch"
    if buf.is_contiguous(memory_format=torch.channels_last_3d) and cudnn_pin.available():
        w16, _ = _fp16_params(conv, buf.shape[1])
        pin = _pin_smallm(conv, buf, w16, n, probe, ref)
        if pin is not None:
            return pin
        parts, _ = _chunk_bufs(probe, n)
        try:
            configs = cudnn_pin.heuristic_configs(list(parts[0].shape), w16)
        except Exception:  # noqa: BLE001
            configs = []
        for cfg in configs:
            try:
                pin = cudnn_pin.PinnedConv(list(buf.shape), w16, cfg, buf.device)
                if torch.equal(_conv_pinned(conv, probe, None, pin), ref):
                    return pin
            except Exception:  # noqa: BLE001
                continue
    return "per_chunk"


# ---- zero-padding causal convs (1x1x1 shortcuts, the encoder's time convs) and AvgDown3D (idea 106) ----
#
# Main: diffusers' WanCausalConv3d.forward always calls F.pad, which with all pads zero returns ``x.clone()``
# (a full D2D pass), and AvgDown3D pads by zero frames on every chunk but the first (another clone). A 1x1x1
# shortcut whose input is (b, t, c, h, w)-contiguous (the decoder's up2 / up3 res0, the encoder's down block 1
# res0: the upsampler's / resample's permuted outputs) is then copied to NCDHW by the conv itself before its GEMM,
# and torch adds its bias in another pass. Here: (1) the conv on x itself without the clone ("nopad"); (2) for a
# 1x1x1 shortcut its GEMM straight from x's frames (``W16 @ x[:, :, t]``, cuBLAS batched over frames, written into
# an NCDHW output through its strides; one GEMM for an NCDHW input) and main's fp16 bias add, which a residual
# block's conv2 forms in its epilogue where conv2 runs cudnn + _finish_cl (``_Biased``, ``_to_ncdhw_rb_kernel``);
# where conv2 runs the CUTLASS kernel (PRAXIS_VAE_CUTLASS_CONV, idea 124) or main's conv, main's bias add is
# materialized first (the same fp32 add rounded to fp16) and added as main's residual; (3) AvgDown3D without the
# zero pad. Each module keeps a form per (input shape, strides, dtype, pointer alignment, autocast) only where its
# first sight (the model's warmup) shows it torch.equal with main's module on the input and on a seeded probe of
# its layout; else main's module. And a residual block's shortcut runs after conv1's dead-latent check
# (``_resblock``).

SHORTCUT_FAST = True   # off: main's diffusers modules (for A/B)
_SC = "_praxis_sc_plans"   # per module: {_sc_key: form name, or None (main's module)}
_SC_W = "_praxis_sc_w"     # per 1x1x1 conv: (fp16 [Co, Ci] weight, fp16 bias), as autocast casts them
_UNSEEN = object()


class _Biased:
    """A 1x1x1 shortcut's output before its bias: the GEMM output ``g`` (fp16, NCDHW) and the fp16 bias. Main's
    tensor is ``g.add_(bias)`` (fp32 add rounded to fp16); conv2's _finish_cl epilogue forms it as it loads, every
    other path (CUTLASS conv2, main's conv, per-chunk) materializes it first."""

    __slots__ = ("g", "b16", "a")

    def __init__(self, g: Tensor, b16: Tensor):
        self.g, self.b16, self.a = g, b16, None

    @property
    def shape(self):
        return self.g.shape

    def fusable(self, y: Tensor) -> bool:
        return bool(self.g.dtype == torch.float16 and self.b16.dtype == torch.float16 and self.g.is_contiguous()
                    and self.b16.is_contiguous() and tuple(self.g.shape) == tuple(y.shape))

    def materialize(self) -> Tensor:
        if self.a is None:
            self.a = self.g + self.b16.view(1, -1, 1, 1, 1)
        return self.a


def _materialize(r):
    return r.materialize() if isinstance(r, _Biased) else r


def _dense(x: Tensor) -> bool:
    """x's elements fill its storage span without gaps or overlaps (dims of size > 1 ordered by stride)."""
    expect = 1
    for s, n in sorted((s, n) for s, n in zip(x.stride(), x.shape) if n > 1):
        if s != expect:
            return False
        expect *= n
    return True


def _sc_key(x: Tensor) -> tuple:
    dt = x.device.type
    return (tuple(x.shape), tuple(x.stride()), x.dtype, x.data_ptr() & 255, torch.is_autocast_enabled(dt),
            torch.get_autocast_dtype(dt))


def _sc_params(conv: nn.Module) -> tuple[Tensor, Tensor]:
    got = getattr(conv, _SC_W, None)
    if got is None:
        w = conv.weight.detach()
        got = (w.to(torch.float16).reshape(w.shape[0], w.shape[1]).contiguous(), conv.bias.detach().to(torch.float16))
        object.__setattr__(conv, _SC_W, got)   # a plain attribute: not a parameter or buffer of the module
    return got


def _sc_gemm(conv: nn.Module, x: Tensor) -> _Biased | None:
    """A 1x1x1 conv's GEMM (no bias) into a fresh NCDHW output, from x's frames where x is (b, t, c, h, w)-
    contiguous (one cuBLAS batch over frames, the output written through its strides) or from x itself where x
    is NCDHW-contiguous; None for another layout."""
    w16, b16 = _sc_params(conv)
    _, Ci, T, H, W = x.shape
    Co = w16.shape[0]
    out = torch.empty((1, Co, T, H, W), device=x.device, dtype=torch.float16)
    fr = x[0].permute(1, 0, 2, 3)   # [T, Ci, H, W]
    if fr.is_contiguous() and T > 1:
        torch.bmm(w16.expand(T, Co, Ci), fr.view(T, Ci, H * W), out=out[0].view(Co, T, H * W).permute(1, 0, 2))
    elif x.is_contiguous():
        torch.mm(w16, x.view(Ci, T * H * W), out=out.view(Co, T * H * W))
    else:
        return None
    return _Biased(out, b16)


def _gemm_ok(conv: nn.Module, x: Tensor) -> bool:
    return bool(tuple(conv.kernel_size) == (1, 1, 1) and tuple(conv.stride) == (1, 1, 1)
                and tuple(conv.dilation) == (1, 1, 1) and conv.groups == 1 and conv.bias is not None
                and x.dtype == torch.float16 and torch.is_autocast_enabled(x.device.type)
                and torch.get_autocast_dtype(x.device.type) == torch.float16)


def _guarded(mod: nn.Module, x: Tensor, main_fn, forms: tuple, run, lazy: bool = False):
    """``main_fn(x)`` (main's module), or the first of ``forms`` (``run(form, x)``) found torch.equal with it at
    this input's key on its first sight (the input and a seeded probe of its layout). The first sight returns
    main's output."""
    plans = getattr(mod, _SC, None)
    if plans is None:
        plans = {}
        object.__setattr__(mod, _SC, plans)
    key = _sc_key(x)
    form = plans.get(key, _UNSEEN)
    if form is _UNSEEN:
        ref = main_fn(x)
        plans[key] = None
        if forms:
            g = torch.Generator(device=x.device).manual_seed(20261215)
            probe = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
            probe.copy_(torch.randn(x.shape, generator=g, device=x.device, dtype=torch.float32))
            pref = main_fn(probe)
            for f in forms:
                try:
                    ok = all(_same(_materialize(run(f, a)), r) for a, r in ((x, ref), (probe, pref)))
                except Exception:  # noqa: BLE001  (a form that does not apply here: main's module)
                    ok = False
                if ok:
                    plans[key] = f
                    break
        return ref
    if form is None:
        return main_fn(x)
    out = run(form, x)
    return out if lazy else _materialize(out)


def _zero_pad_conv(conv: nn.Module, x: Tensor, lazy: bool = False):
    """``conv(x)`` for a WanCausalConv3d with zero padding (a 1x1x1 shortcut, the encoder's time conv) without
    F.pad's clone, and for a 1x1x1 one its GEMM from x's frames (lazy: may return a :class:`_Biased`). Anything
    else (nn.Identity, a padded conv, SHORTCUT_FAST off): ``conv(x)``."""
    if not (SHORTCUT_FAST and isinstance(conv, nn.Conv3d) and tuple(getattr(conv, "_padding", (1,))) == (0,) * 6
            and tuple(conv.padding) == (0, 0, 0) and conv.padding_mode == "zeros" and x.dim() == 5 and x.is_cuda
            and x.shape[0] == 1 and _dense(x)):
        return conv(x)
    forms = ("gemm", "nopad") if _gemm_ok(conv, x) else ("nopad",)
    return _guarded(conv, x, conv, forms, lambda f, a: _sc_gemm(conv, a) if f == "gemm"
                    else nn.Conv3d.forward(conv, a), lazy)


def _avg_down_nopad(avg: nn.Module, x: Tensor) -> Tensor:
    """AvgDown3D.forward (diffusers) on an input whose frame count needs no padding, without F.pad's clone."""
    B, C, T, H, W = x.shape
    ft, fs = avg.factor_t, avg.factor_s
    x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs)
    x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
    x = x.view(B, C * avg.factor, T // ft, H // fs, W // fs)
    x = x.view(B, avg.out_channels, avg.group_size, T // ft, H // fs, W // fs)
    return x.mean(dim=2)


def _avg_down(avg: nn.Module, x: Tensor) -> Tensor:
    from diffusers.models.autoencoders.autoencoder_kl_wan import AvgDown3D
    if not (SHORTCUT_FAST and type(avg) is AvgDown3D and x.dim() == 5 and x.is_cuda
            and x.shape[2] % avg.factor_t == 0):
        return avg(x)
    return _guarded(avg, x, avg, ("nopad",), lambda f, a: _avg_down_nopad(avg, a))


def _resample_down(ds: nn.Module, x: Tensor, cache: list, idx: list) -> Tensor:
    """``WanResample.forward(x, feat_cache, feat_idx)`` of an encoder downsampler (diffusers' code), its
    downsample3d time conv through :func:`_zero_pad_conv`."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample
    if not (SHORTCUT_FAST and type(ds) is WanResample and ds.mode == "downsample3d"):
        if _ds_gather_on() and ds.mode == "downsample2d":   # idea 243 (downsample2d ignores the cache)
            return _ds_gather(ds, x, lambda v: ds(v, feat_cache=cache, feat_idx=idx))
        return ds(x, feat_cache=cache, feat_idx=idx)
    b, c, t, h, w = x.size()
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    x = ds.resample(x)
    x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
    i = idx[0]
    if cache[i] is None:
        cache[i] = x.clone()
        idx[0] += 1
    else:
        cache_x = x[:, :, -1:, :, :].clone()
        x = _zero_pad_conv(ds.time_conv, torch.cat([cache[i][:, :, -1:, :, :], x], 2))
        cache[i] = cache_x
        idx[0] += 1
    return x


def _sc_fn(mod: nn.Module, kind: str):
    """The per-chunk fn :func:`_op` runs for a shortcut / time conv / AvgDown3D (main's module when off)."""
    if not SHORTCUT_FAST:
        return mod
    if kind == "avg":
        return lambda t: _avg_down(mod, t)
    return lambda t: _zero_pad_conv(mod, t)


def sc_report(model: nn.Module) -> dict:
    """The forms kept per module kind: {kind: {form or 'main': count of input keys}}; the encoder down blocks'
    ``x + AvgDown3D(x_copy)`` (idea 112) as kind 'AvgDown3D+add', form 'triton'."""
    rep: dict = {}
    for n, m in model.named_modules():
        for attr, kind in ((_SC, None), (_AVGADD, "AvgDown3D+add")):
            plans = getattr(m, attr, None)
            if not plans:
                continue
            if kind is None:
                kind = type(m).__name__ + (":1x1x1" if getattr(m, "kernel_size", None) == (1, 1, 1) else "")
            d = rep.setdefault(kind, {})
            for f in plans.values():
                f = f if attr == _SC else (None if f is None else "triton")
                d[f or "main"] = d.get(f or "main", 0) + 1
    return rep


# ---- the encoder down blocks' x + AvgDown3D(x_copy) as one Triton kernel (idea 112, vae_avgadd) ----
#
# Main: AvgDown3D's permuted copy of x_copy, its fp16 mean over the group (both through _avg_down's nopad form
# or diffusers' module, per chunk or batched through _op) and the block's add. Here one kernel gathers each
# output's group from x_copy, sums it in fp32 in index order, scales, rounds to fp16 and adds x (one fp16
# rounding), written in the strides main's add gives. Kept per (chunks, x's key, x_copy's key) only where its
# first sight (the model's warmup) shows it torch.equal (dtype, shape, strides) with main's expression and with
# diffusers' ``x + avg_shortcut(x_copy)`` (per chunk) on the input and on seeded probes of both layouts; else
# main's expression.

AVG_ADD_FUSED = True   # off: main's expression (for A/B)
_AVGADD = "_praxis_avgadd"   # per AvgDown3D: {(chunks, x key, x_copy key): output strides, or None (main's)}


def _avg_add(avg: nn.Module, x: Tensor, x_copy: Tensor, main_fn) -> Tensor:
    """``main_fn(x, x_copy)`` (main's ``x + AvgDown3D(x_copy)``), or the Triton kernel where it was found
    torch.equal with it at this key's first sight (which returns main's output)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import AvgDown3D
    if not (AVG_ADD_FUSED and SHORTCUT_FAST and type(avg) is AvgDown3D):
        return main_fn(x, x_copy)
    from . import vae_avgadd
    geo = vae_avgadd.geometry(x, x_copy, avg)
    if geo is None:
        return main_fn(x, x_copy)
    plans = getattr(avg, _AVGADD, None)
    if plans is None:
        plans = {}
        object.__setattr__(avg, _AVGADD, plans)
    n = _CHUNKS[0]
    key = (n, _sc_key(x), _sc_key(x_copy))
    got = plans.get(key, _UNSEEN)
    if got is _UNSEEN:
        ref = main_fn(x, x_copy)
        plans[key] = None
        try:
            g = torch.Generator(device=x.device).manual_seed(20261215)
            pairs = [(x, x_copy, ref)]
            px = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
            px.copy_(torch.randn(x.shape, generator=g, device=x.device, dtype=torch.float32))
            pc = torch.empty_strided(x_copy.shape, x_copy.stride(), device=x.device, dtype=x_copy.dtype)
            pc.copy_(torch.randn(x_copy.shape, generator=g, device=x.device, dtype=torch.float32))
            pairs.append((px, pc, main_fn(px, pc)))
            ok = True
            for a, b, r in pairs:
                # the oracle: diffusers' module, once per chunk as main's schedule runs it
                orc = a + (avg(b) if n == 1 else _op_per_chunk(avg, b, n, 0))
                got_ = vae_avgadd.avg_add(a, b, avg, tuple(r.stride()), geo)
                ok = ok and _same(r, orc) and _same(got_, r)
            if ok:
                plans[key] = tuple(ref.stride())
        except Exception:  # noqa: BLE001  (fail closed: main's expression)
            plans[key] = None
        return ref
    if got is None:
        return main_fn(x, x_copy)
    return vae_avgadd.avg_add(x, x_copy, avg, got, geo)


# ---- idea 243 (branch 186, PRAXIS_VAE_DS_GATHER): down block 0's downsample2d on a channels-last padded gather ----
#
# Main: WanResample.forward (mode downsample2d): x.permute(0,2,1,3,4).reshape(b*t, c, h, w) (a view), ZeroPad2d's
# NCHW padded copy, cudnn's nchwToNhwc of it, the conv and nhwcToNchw of the output. Here vae_dsgather.pad_cl writes
# the padded input channels-last (a pure fp16 copy) and the conv runs on it with the fp16 weight / bias autocast casts
# the module's to; the output made contiguous (main's strides). Kept per input key only where its first sight shows
# it torch.equal (dtype, shape, strides) with main's module on the input and on a seeded probe; else main's module.

_DSG = "_praxis_ds_gather"   # per downsample2d WanResample: {x key: True (kept) / False (main's)}


def _ds_gather_on() -> bool:
    return bool(getattr(_praxis_settings, "PRAXIS_VAE_DS_GATHER", False))


def _ds_gather_ok(ds: nn.Module, x: Tensor) -> bool:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample
    if not (SHORTCUT_FAST and type(ds) is WanResample and ds.mode == "downsample2d"):
        return False
    r = getattr(ds, "resample", None)
    if not (isinstance(r, nn.Sequential) and len(r) == 2 and type(r[0]) is nn.ZeroPad2d
            and tuple(r[0].padding) == (0, 1, 0, 1) and type(r[1]) is nn.Conv2d):
        return False
    conv = r[1]
    dt = x.device.type
    return bool(x.dim() == 5 and x.is_cuda and x.dtype == torch.float16 and tuple(conv.padding) == (0, 0)
                and conv.padding_mode == "zeros" and torch.is_autocast_enabled(dt)
                and torch.get_autocast_dtype(dt) == torch.float16)


def _ds_gather_run(ds: nn.Module, x: Tensor) -> Tensor:
    from . import vae_dsgather
    conv = ds.resample[1]
    w16, b16 = _fp16_params(conv)
    b, _, t = x.shape[:3]
    y = vae_dsgather.ds_conv(x, w16, b16, conv.stride, conv.dilation, conv.groups)
    return y.view(b, t, y.size(1), y.size(2), y.size(3)).permute(0, 2, 1, 3, 4)


def _ds_gather(ds: nn.Module, x: Tensor, main_fn) -> Tensor:
    """``main_fn(x)`` (main's downsample2d WanResample on x), or the gather + channels-last conv where its first
    sight at this key showed it torch.equal with main's module."""
    if not (_ds_gather_on() and _ds_gather_ok(ds, x)):
        return main_fn(x)
    plans = getattr(ds, _DSG, None)
    if plans is None:
        plans = {}
        object.__setattr__(ds, _DSG, plans)
    key = _sc_key(x)
    got = plans.get(key, _UNSEEN)
    if got is _UNSEEN:
        ref = main_fn(x)
        plans[key] = False
        try:
            g = torch.Generator(device=x.device).manual_seed(20261215)
            px = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
            px.copy_(torch.randn(x.shape, generator=g, device=x.device, dtype=torch.float32))
            ok = True
            for a, r in ((x, ref), (px, main_fn(px))):
                orc = ds(a)   # the oracle: diffusers' module
                ok = ok and _same(r, orc) and _same(_ds_gather_run(ds, a), r)
            plans[key] = bool(ok)
        except Exception:  # noqa: BLE001  (fail closed: main's module)
            plans[key] = False
        return ref
    if not got:
        return main_fn(x)
    return _ds_gather_run(ds, x)


class _Dead(Exception):
    """Raised inside a decoder pass once nothing left in it reaches a kept output frame."""


class _Skip:
    """The dead-work schedule of one decode (``keep_last``): ``thr[conv]`` is the first output-frame index whose
    value that causal conv's output must hold (convs after the last temporal upsampler only; every other op runs
    on every frame), ``last`` the last output-frame index of the latent being decoded."""

    __slots__ = ("thr", "last")

    def __init__(self, thr: dict):
        self.thr = thr
        self.last = -1


def _cached(fn, x, conv, cache, idx, *extra, residual=None, skip: _Skip | None = None, raw: bool = False):
    i = idx[0]
    thr = None if skip is None else skip.thr.get(conv)
    if thr is not None and skip.last < thr:
        # This latent's output of the conv reaches no kept frame, and (thresholds rising by CACHE_T per cached
        # conv) neither does anything after it in the pass. Its last CACHE_T input frames feed the next latent's
        # first CACHE_T outputs of this conv: build that cache (main's kernel on main's input) when those reach a
        # kept frame. Deeper caches stay as they are: None (zeros) until a latent first reaches that conv, and
        # they feed only dead outputs (the next latent's first CACHE_T frames there are below that conv's
        # threshold).
        if skip.last >= thr - CACHE_T:
            _, cache[i] = fn(x, *extra, cache[i], owner=conv)
        raise _Dead
    zero = cache[i] is None   # the buffer's cache frames are zeros (the pass's first chunk / latent)
    buf, cache[i] = fn(x, *extra, cache[i], owner=conv)   # the conv's held input buffer; cache[i] a view of it
    idx[0] += 1
    n = _CHUNKS[0]
    # with several chunks in the frame axis (encode_latent's batched segments): each frame main's per-chunk bits
    raw = raw and _S3
    return _conv(conv, buf, residual, raw, zero) if n == 1 else _conv_chunked(conv, buf, residual, n, raw)


def _resblock(blk, x: Tensor, cache: list, idx: list, skip: _Skip | None = None) -> Tensor:
    if not isinstance(blk.nonlinearity, nn.SiLU):
        raise ValueError("fused VAE expects SiLU")
    if _CHUNKS[0] == 1 and SHORTCUT_FAST:
        # the shortcut after conv1's dead-latent check (a dead pass never computes it), then conv2(...) + h with
        # h's bias add formed in conv2's epilogue where it can be (_Biased)
        x0 = x
        x = _cached(norm_silu_pad, x, blk.conv1, cache, idx, blk.norm1, skip=skip, raw=True)
        h = _zero_pad_conv(blk.conv_shortcut, x0, lazy=True)
        return _cached(norm_silu_pad, x, blk.conv2, cache, idx, blk.norm2, residual=h, skip=skip)
    h = blk.conv_shortcut(x) if _CHUNKS[0] == 1 else _op(blk.conv_shortcut, _sc_fn(blk.conv_shortcut, "conv"), x)
    # conv1's output feeds only conv2's norm: handed over raw (channels-last, bias not yet added; see _Raw)
    x = _cached(norm_silu_pad, x, blk.conv1, cache, idx, blk.norm1, skip=skip, raw=True)
    return _cached(norm_silu_pad, x, blk.conv2, cache, idx, blk.norm2, residual=h, skip=skip)   # conv2(...) + h


def _mid(mb, x: Tensor, cache: list, idx: list) -> Tensor:
    x = _resblock(mb.resnets[0], x, cache, idx)
    for attn, res in zip(mb.attentions, mb.resnets[1:]):
        if attn is not None:
            # NCDHW as a 1-frame pass returns it (its permuted + identity sum is contiguous there; with several
            # frames it comes out in another layout, and the next norm's channel reduction would sum in another
            # order). A no-op on 1-frame passes.
            x = (attn(x) if _CHUNKS[0] == 1 else _op(attn, attn, x)).contiguous()
        x = _resblock(res, x, cache, idx)
    return x


def _head(m, x: Tensor, cache: list, idx: list, skip: _Skip | None = None) -> Tensor:
    if not isinstance(m.nonlinearity, nn.SiLU):
        raise ValueError("fused VAE expects SiLU")
    return _cached(norm_silu_pad, x, m.conv_out, cache, idx, m.norm_out, skip=skip)


def _down_block(layer, x: Tensor, cache: list, idx: list) -> Tensor:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualDownBlock
    if not isinstance(layer, WanResidualDownBlock):
        raise ValueError("fused VAE expects the Wan2.2 residual encoder")
    x_copy = x
    for res in layer.resnets:
        x = _resblock(res, x, cache, idx)
    if _CHUNKS[0] == 1:
        if layer.downsampler is not None:
            x = _resample_down(layer.downsampler, x, cache, idx)
        return _avg_add(layer.avg_shortcut, x, x_copy, lambda a, b: a + _avg_down(layer.avg_shortcut, b))
    if layer.downsampler is not None:
        x = _downsample(layer.downsampler, x, cache, idx)
    return _avg_add(layer.avg_shortcut, x, x_copy,
                    lambda a, b: a + _op(layer.avg_shortcut, _sc_fn(layer.avg_shortcut, "avg"), b))


def _enc_segments(enc) -> list:
    """The encoder as consecutive segments ``fn(x, cache, idx)``: conv_in + down block 0, each later down block,
    the mid block, the head. One pass of all of them in order is :func:`_encoder`."""
    segs = [lambda x, c, i: _down_block(enc.down_blocks[0], _cached(pad_cast16, x, enc.conv_in, c, i), c, i)]
    segs += [lambda x, c, i, b=b: _down_block(b, x, c, i) for b in enc.down_blocks[1:]]
    segs += [lambda x, c, i: _mid(enc.mid_block, x, c, i), lambda x, c, i: _head(enc, x, c, i)]
    return segs


def _encoder(enc, x: Tensor, cache: list, idx: list) -> Tensor:
    """One encoder pass: the segments of :func:`_enc_segments` in order."""
    x = _cached(pad_cast16, x, enc.conv_in, cache, idx)
    for layer in enc.down_blocks:
        x = _down_block(layer, x, cache, idx)
    x = _mid(enc.mid_block, x, cache, idx)
    return _head(enc, x, cache, idx)


# Encoder segments (see _enc_segments) from which the chunks after the first run as one pass over all of them
# instead of one pass per 4-frame chunk: down block 2 (28x104, 2 frames per chunk), down block 3, mid and head
# (14x52, 1 frame per chunk), where one chunk's GEMMs fill a fraction of the GPU. Same windows (see
# encode_latent); the convs' bits at the batched shapes are checked against the per-chunk passes (S0).
ENC_BATCH_FROM = 2

# Idea 177: the segment (down block 3, 14x52) from which, in a clip with chunks after the first frame
# (PRAXIS_VAE_ENC_FOLD on), the first frame stops running alone and joins the chunks' batched pass as its first
# 1-frame chunk (n_chunks + 1 chunks). The seg >= ENC_FOLD_FROM convs then start with their caches None: the
# batched buffer is [zeros, f0, c1 .. cn], so chunk 0's window [0, 0, f0] is the first frame's 1-frame-pass input
# and chunk 1's [0, f0, c1] is what main's chunk 1 sees (cache [f0], one zero frame prepended). Every frame there
# is 1 frame per chunk; each conv / per-frame op keeps main's per-chunk bits (_conv_chunked, _op).
ENC_FOLD_FROM = 3


def _decoder(dec, x: Tensor, cache: list, idx: list, first_chunk: bool, skip: _Skip | None = None,
             pass_a: tuple[Tensor, Tensor] | None = None, sub: tuple[int, int] | None = None) -> Tensor:
    """One decoder pass of one latent. With ``pass_a`` = (up block 0's resnet output, the mid output) of this
    latent from :func:`decode_pass_a`, conv_in, the mid block and up block 0's resnets are skipped (already run,
    ``idx`` past their caches) and the pass starts at up block 0's upsampler. With ``sub`` = (frames, k0), up blocks
    k0.. and the head run as sub-passes of ``frames`` frames (:func:`_decoder_sub`)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualUpBlock
    if pass_a is None:
        x = _cached(pad_cast, x, dec.conv_in, cache, idx)
        x = _mid(dec.mid_block, x, cache, idx)
    for k, up in enumerate(dec.up_blocks):
        if not isinstance(up, WanResidualUpBlock):
            raise ValueError("fused VAE expects the Wan2.2 residual decoder")
        if sub is not None and k == sub[1] and x.shape[2] > sub[0] and x.shape[2] % sub[0] == 0:
            x_copy = x
            for res in up.resnets[:sub[2]]:   # the block's first resnets on the whole latent (main's pass)
                x = _resblock(res, x, cache, idx, skip)
            return _decoder_sub(dec, x, x_copy, cache, idx, first_chunk, skip, sub)
        if k == 0 and pass_a is not None:
            x, x_copy = pass_a
        else:
            x_copy = x
            for res in up.resnets:
                x = _resblock(res, x, cache, idx, skip)
        if up.upsampler is not None:
            x = _upsample(up, x, x_copy, cache, idx, first_chunk)   # upsampler, then + avg_shortcut(x_copy)
        elif up.avg_shortcut is not None:
            x = x + up.avg_shortcut(x_copy, first_chunk=first_chunk)
    return _head(dec, x, cache, idx, skip)


def _decoder_tail(dec, x: Tensor, cache: list, idx: list, first_chunk: bool, skip: _Skip | None, k0: int,
                  r0: int = 0, x_copy0: Tensor | None = None, head: bool = True) -> Tensor:
    """Up blocks k0.. and (``head``) the head of one (sub-)pass (``_decoder``'s loop from k0), block k0 from its
    resnet r0 on (``x_copy0``: that block's input, for its shortcut)."""
    for j, up in enumerate(dec.up_blocks[k0:]):
        x_copy = x_copy0 if j == 0 and r0 else x
        for res in (up.resnets[r0:] if j == 0 else up.resnets):
            x = _resblock(res, x, cache, idx, skip)
        if up.upsampler is not None:
            x = _upsample(up, x, x_copy, cache, idx, first_chunk)
        elif up.avg_shortcut is not None:
            x = x + up.avg_shortcut(x_copy, first_chunk=first_chunk)
    return _head(dec, x, cache, idx, skip) if head else x


# Idea 228: with the decoder sub-passes on, the head (norm_out + SiLU + conv_out) runs once per latent on all its
# frames (main's T-frame conv_out), each live sub-pass's output normed straight into its frames of the head's
# input buffer (:func:`_head_parts`); False: the head per sub-pass (branch 152's A2).
SUB_HEAD_WHOLE = True


def _head_parts(m, parts: list, T: int, cache: list, idx: list, skip: _Skip | None) -> Tensor:
    """``_head`` of a latent's T frames given as consecutive frame groups ``parts`` (the live sub-passes' last up
    block outputs: a suffix of the latent's frames). conv_out's padded input buffer is main's for the T-frame
    latent (the held buffer / ring window with the cache loaded, or a fresh one for a None cache); each part's
    ``silu(norm(.))`` (the per-position norm: the same op per frame, checked per input shape and buffer layout by
    ``_norm_into``'s first sight) goes to its frames, and the conv runs on the whole buffer as main's head does.
    The dead-work skip is main's (``_cached``): a dead head only builds the next latent's cache (the buffer's last
    CACHE_T frames, which the live parts must cover); a live head needs every frame (else RuntimeError: the
    first-sight guard fails closed)."""
    if not isinstance(m.nonlinearity, nn.SiLU):
        raise ValueError("fused VAE expects SiLU")
    conv, norm = m.conv_out, m.norm_out
    if not (norm.channel_first and isinstance(norm.bias, float) and norm.bias == 0.0):
        raise ValueError("fused VAE norm expects WanRMS_norm(channel_first=True, bias=False)")
    i = idx[0]
    thr = None if skip is None else skip.thr.get(conv)
    dead = thr is not None and skip.last < thr
    if dead and skip.last < thr - CACHE_T:
        raise _Dead
    live = sum(p.shape[2] for p in parts)
    if (not dead and live != T) or live < CACHE_T or live > T:
        raise RuntimeError(f"fused VAE sub-pass head: {live} of {T} frames live (dead head: {dead})")
    _, C, _, H, W = parts[0].shape
    zero = cache[i] is None
    buf = _conv_input(C, T, H, W, parts[0].device, cache[i], conv)
    t = T - live
    for p in parts:
        tf = p.shape[2]
        _norm_into(p, norm, buf[:, :, t: t + tf + CACHE_T])
        t += tf
    cache[i] = buf[:, :, -CACHE_T:]   # owner's buffer: a view (norm_silu_pad's with owner)
    if dead:
        raise _Dead
    idx[0] += 1
    return _conv(conv, buf, None, False, zero)


def _subpass_ok(dec, k0: int) -> bool:
    """Whether up blocks k0.. work per frame outside their causal convs (no time resampling), so a pass over
    consecutive frame groups, each conv continuing its cache, sees main's windows."""
    return 0 < k0 < len(dec.up_blocks) and not any(_temporal(up) for up in dec.up_blocks[k0:])


def _decoder_sub(dec, x: Tensor, x_copy: Tensor, cache: list, idx: list, first_chunk: bool, skip: _Skip | None,
                 sub: tuple[int, int, int]) -> Tensor:
    """Idea 193: up blocks k0.. (block k0 from its resnet r0, its first resnets already run on the whole latent:
    ``x`` their output, ``x_copy`` the block's input) and the head of one latent's pass as T / f consecutive
    sub-passes of f frames.

    Each sub-pass restarts at the same cache index; every causal conv there prepends its cache (the previous
    sub-pass's last CACHE_T input frames, as within main's T-frame window), and every other op there works per
    frame (``_subpass_ok``), so each output frame has main's inputs. The dead-work skip (``_Skip``) runs per
    sub-pass: ``skip.last`` is the sub-pass's last output frame, so a conv's output frames below its threshold are
    skipped (their caches built where needed) at sub-pass granularity instead of the latent's. A sub-pass with
    nothing kept raises nothing here; the latent is dead (``_Dead``) only if all are. The live sub-passes' outputs
    (a suffix of the latent's frames: thresholds only rise) are concatenated along time. Exactness against main's
    T-frame pass is decided per decode shape by :func:`decode_sample`'s first-sight guard."""
    f, k0, r0 = sub
    T = x.shape[2]
    start = idx[0]
    last = None if skip is None else skip.last
    outs = []
    whole = SUB_HEAD_WHOLE   # idea 228: the head once on the latent's frames (_head_parts)

    def frames(t: Tensor, j: int) -> Tensor:
        part = t[:, :, j * f:(j + 1) * f]
        return part if _dense(part) else part.contiguous()
    try:
        for j in range(T // f):
            part = frames(x, j)
            xc = frames(x_copy, j) if r0 else None
            if skip is not None:
                skip.last = last - (T - (j + 1) * f)
            idx[0] = start
            try:
                outs.append(_decoder_tail(dec, part, cache, idx, first_chunk, skip, k0, r0, xc, head=not whole))
            except _Dead:
                if outs:
                    raise RuntimeError("fused VAE sub-pass: a dead sub-pass after a live one") from None
    finally:
        if skip is not None:
            skip.last = last
    if not outs:
        raise _Dead
    if whole:
        return _head_parts(dec, outs, T, cache, idx, skip)   # skip.last: the latent's last frame again
    return outs[0] if len(outs) == 1 else torch.cat(outs, 2)


# The decoder's 14x52 level (conv_in, the mid block, up block 0's resnets) as one pass over all latents instead of
# one 1-frame pass per latent (see decode_pass_a); False: main's per-latent schedule.
DEC_PASS_A = True


def _pass_a_convs(dec) -> list:
    """The causal convs :func:`decode_pass_a` runs, in cache-index order."""
    convs = [dec.conv_in]
    for res in dec.mid_block.resnets:
        convs += [res.conv1, res.conv2]
    for res in dec.up_blocks[0].resnets:
        convs += [res.conv1, res.conv2]
    return convs


def _pass_a_ok(dec, skip: _Skip | None) -> bool:
    """Whether the decoder has the layout :func:`decode_pass_a` expects and no dead-work threshold sits on one of
    its convs (they run on every latent in main's schedule too)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualUpBlock
    up = dec.up_blocks[0] if len(dec.up_blocks) else None
    if not isinstance(up, WanResidualUpBlock) or up.upsampler is None or not up.resnets:
        return False
    return skip is None or not any(c in skip.thr for c in _pass_a_convs(dec))


def decode_pass_a(dec, x: Tensor, cache: list) -> tuple[Tensor, Tensor, int]:
    """conv_in, the mid block and up block 0's resnets of ``x``'s latents (``[1, C, n, h, w]``, one frame per
    latent) as one pass over all n of them, continuing the decoder feature cache ``cache`` (None entries: the
    first latents of a decode).

    Main runs them once per latent (1-frame passes, ``_decoder``); each causal conv there prepends its cache, the
    previous latents' last CACHE_T input frames. Here each causal conv's buffer holds ``[cache, f0 .. f(n-1)]``, so
    latent j's window (frames j .. j + CACHE_T) is main's per-latent input, and each conv keeps main's per-latent
    bits (:func:`_conv_chunked`: cudnn's pick at the batched shape, main's per-latent engine config pinned, or
    per latent, decided once per shape on a probe); the norm denominators, shortcuts and the mid attention work
    per frame (:func:`_op`). Returns (up block 0's resnet output, the mid output (its ``x_copy``), the next cache
    index), and leaves ``cache`` as main's after latent n - 1.
    """
    idx = [0]
    _CHUNKS[0] = x.shape[2]
    try:
        h = _cached(pad_cast, x, dec.conv_in, cache, idx)
        h = _mid(dec.mid_block, h, cache, idx)
        mid = h
        for res in dec.up_blocks[0].resnets:
            h = _resblock(res, h, cache, idx)
    finally:
        _CHUNKS[0] = 1
    return h, mid, idx[0]


def _temporal(up) -> bool:
    """Whether an up block mixes or resamples frames outside its causal convs (a time upsampler or shortcut)."""
    ups, avg = up.upsampler, up.avg_shortcut
    return (ups is not None and ups.mode != "upsample2d") or (avg is not None and avg.factor_t != 1)


def _skip_plan(dec, n_latents: int, keep_last: int) -> tuple[_Skip, list[int]] | None:
    """The dead-work schedule of decoding ``n_latents`` latents of which only the last ``keep_last`` output frames
    are kept, and each latent's last output-frame index; None when every frame is kept.

    Walks the decoder backwards from the head: a 3-tap causal conv whose output must hold frames >= t needs its
    input at frames >= t - CACHE_T; per-frame ops (norms, 1x1x1 shortcuts, upsample2d, DupUp3D with factor_t 1)
    keep t; a residual block's output at >= t needs conv2 >= t, conv1 >= t - 2, its input >= t - 4. The walk stops
    at the last up block that resamples time: it and everything before it run on every frame."""
    per = 1
    for up in dec.up_blocks:
        if up.upsampler is not None and up.upsampler.mode == "upsample3d":
            per *= 2
        elif _temporal(up):
            return None   # an unknown time resampling: decode everything
    ends = [1 + per * i for i in range(n_latents)]   # output frames through latent i (the first latent gives 1)
    total = ends[-1]
    if keep_last >= total:
        return None
    t = total - keep_last
    thr = {dec.conv_out: t}
    chain = [t]
    t -= CACHE_T
    for up in reversed(dec.up_blocks):
        if _temporal(up):
            break
        for res in reversed(up.resnets):
            thr[res.conv2] = t
            thr[res.conv1] = t - CACHE_T
            chain += [t, t - CACHE_T]
            t -= 2 * CACHE_T
    # The skip's argument: thresholds rise by >= CACHE_T from each thresholded conv to the next (execution order)
    if any(a - b < CACHE_T for a, b in zip(chain, chain[1:])):
        return None
    return _Skip(thr), [e - 1 for e in ends]


def _check_untiled(m) -> None:
    if m.use_tiling or m.use_slicing:
        raise ValueError("fused VAE path does not tile or slice")


def encode_latent(m, x: Tensor, batch_from: int | None = None) -> Tensor:
    """``AutoencoderKLWan._encode`` (untiled) of a ``(1, 3, T, H, W)`` clip, under the caller's autocast.

    diffusers runs the encoder on the first frame and then once per 4-frame chunk. Here the first frame runs
    alone and, of the chunks after it, segments ``[0, batch_from)`` run once per chunk and segments
    ``[batch_from, end)`` once over all chunks (``batch_from`` = number of segments: diffusers' schedule). The
    frames each op sees are the same: a causal conv prepends its cache's last CACHE_T input frames (the last
    frames of the previous chunk) in either schedule; a downsample3d time conv (kernel 3, stride 2, its cache the
    previous input frame) sees windows that start at even frame offsets, and every chunk has an even frame count
    at its input; AvgDown3D averages aligned pairs of frames (pads only the 1-frame first chunk); norms,
    shortcuts, spatial resamplers and attention work per frame or per position.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify
    _check_untiled(m)
    if m.config.patch_size is not None:
        x = patchify(x, patch_size=m.config.patch_size)
    cache: list = [None] * m._cached_conv_counts["encoder"]
    n_chunks = (x.shape[2] - 1) // 4
    segs = _enc_segments(m.encoder)
    split = ENC_BATCH_FROM if batch_from is None else batch_from
    split = max(0, min(split, len(segs)))
    # idea 177: the first frame joins the chunks' batched pass from segment ENC_FOLD_FROM (read per call)
    fold = ENC_FOLD_FROM if (n_chunks and _praxis_settings.PRAXIS_VAE_ENC_FOLD
                             and split <= ENC_FOLD_FROM < len(segs)) else None
    if fold is None:
        out = _encoder(m.encoder, x[:, :, :1], cache, [0])
        stop = len(segs)
    else:
        fidx = [0]
        out = x[:, :, :1]
        for seg in segs[:fold]:
            out = seg(out, cache, fidx)
        stop = fold
    if n_chunks:
        start = [0]
        outs = []
        for i in range(n_chunks):
            idx = [0]
            h = x[:, :, 1 + 4 * i: 5 + 4 * i]
            for seg in segs[:min(split, stop)]:
                h = seg(h, cache, idx)
            outs.append(h)
            start = idx
        if split < len(segs):
            h = x[:, :, 1: 1 + 4 * n_chunks] if split == 0 else torch.cat(outs, 2) if len(outs) > 1 else outs[0]
            idx = start
            _CHUNKS[0] = n_chunks   # each causal conv keeps main's per-chunk bits (_conv_chunked)
            try:
                for seg in segs[split:stop]:
                    h = seg(h, cache, idx)
                if fold is not None:
                    if idx[0] != fidx[0] or out.shape[2] != 1 or h.shape[2] != n_chunks:
                        raise ValueError("fused VAE: the folded encoder tail expects 1-frame chunks at one cache "
                                         f"index (first {tuple(out.shape)} @ {fidx[0]}, chunks "
                                         f"{tuple(h.shape)} @ {idx[0]})")
                    h = torch.cat([out, h], 2)
                    _CHUNKS[0] = n_chunks + 1   # the first frame as chunk 0 (caches None: zeros before it)
                    for seg in segs[fold:]:
                        h = seg(h, cache, idx)
            finally:
                _CHUNKS[0] = 1
            outs = [h]
        out = outs[0] if fold is not None else torch.cat([out] + outs, 2)
    return m.quant_conv(out)


DEC_SUBPASS: tuple | bool | None = None   # (frames, k0[, r0]) / False: override the settings (for A/B)
_SUBPASS_OK: dict = {}     # (id(model), z shape, dtype, keep_last, sub): the sub-pass decode is torch.equal main's
_SUBPASS_LOG: list = []    # one dict per first-sight decision


def _subpass_setting(m) -> tuple[int, int, int] | None:
    """(frames per sub-pass, first up block, its first resnet) or None (main's schedule)."""
    if DEC_SUBPASS is not None:
        sub = DEC_SUBPASS or None
    else:
        f = int(getattr(_praxis_settings, "PRAXIS_VAE_DEC_SUBPASS", 0) or 0)
        sub = (f, int(getattr(_praxis_settings, "PRAXIS_VAE_DEC_SUBPASS_FROM", 2)),
               int(getattr(_praxis_settings, "PRAXIS_VAE_DEC_SUBPASS_RES", 0))) if f > 0 else None
    if sub is None:
        return None
    sub = tuple(int(v) for v in sub) + (0,) * (3 - len(sub))
    if sub[0] < 1 or not _subpass_ok(m.decoder, sub[1]) or not 0 <= sub[2] < len(m.decoder.up_blocks[sub[1]].resnets):
        return None
    return sub


def _sub_convs(dec, k0: int, r0: int = 0) -> list:
    """The causal convs the sub-passes run (block k0 from resnet r0, later blocks, the head unless it runs on the
    whole latent: SUB_HEAD_WHOLE)."""
    convs = [] if SUB_HEAD_WHOLE else [dec.conv_out]
    for j, up in enumerate(dec.up_blocks[k0:]):
        for res in (up.resnets[r0:] if j == 0 else up.resnets):
            convs += [res.conv1, res.conv2]
    return convs


def _drop_held(dec, sub: tuple, keep) -> int:
    """Drop the held buffers / rings of the sub-pass levels' convs whose data-frame count ``keep(T)`` rejects (the
    other schedule's: nothing serves them once the guard decided); returns the bytes released."""
    n = 0
    for conv in _sub_convs(dec, sub[1], sub[2]):
        bufs = getattr(conv, _BUFS, None)
        if not bufs:
            continue
        for key in [k for k in bufs if not keep(k[1])]:
            b = bufs.pop(key)
            n += b.untyped_storage().nbytes()
    return n


def subpass_report() -> list:
    return [dict(r) for r in _SUBPASS_LOG]


def decode_sample(m, z: Tensor, keep_last: int | None = None) -> Tensor:
    """``AutoencoderKLWan._decode(z).sample`` (untiled), under the caller's autocast; with ``keep_last`` its last
    ``keep_last`` frames, bitwise, skipping the decoder work that reaches none of them (see :func:`_skip_plan`).

    With the decoder sub-passes on (PRAXIS_VAE_DEC_SUBPASS, idea 193; read per call), the first decode at a shape
    decides them: main's schedule on ``z`` and on a seeded probe, then the sub-passes on ``z`` twice and on the
    probe; kept only if all three are torch.equal with main's (dtype, shape, strides), else main's schedule there
    (fail closed, logged). The first sight returns main's output; the other schedule's held buffers at the
    sub-pass levels are released."""
    sub = _subpass_setting(m)
    if sub is None:
        return _decode_sample(m, z, keep_last, None)
    key = (id(m), tuple(z.shape), z.dtype, keep_last, sub, bool(SUB_HEAD_WHOLE))
    ok = _SUBPASS_OK.get(key)
    if ok is None:
        return _subpass_decide(m, z, keep_last, sub, key)
    return _decode_sample(m, z, keep_last, sub if ok else None)


def _subpass_decide(m, z: Tensor, keep_last: int | None, sub: tuple[int, int], key: tuple) -> Tensor:
    import time
    t0 = time.monotonic()
    ref = _decode_sample(m, z, keep_last, None)
    g = torch.Generator(device=z.device).manual_seed(20261215)
    zf = z.float()
    probe = (torch.randn(z.shape, generator=g, device=z.device, dtype=torch.float32) * zf.std() + zf.mean()).to(z.dtype)
    del zf
    pref = _decode_sample(m, probe, keep_last, None)
    f, k0, r0 = sub
    freed = _drop_held(m.decoder, sub, lambda t: t <= f)   # main's wider buffers there: before the sub-pass ones
    err = None
    try:
        outs = [_decode_sample(m, a, keep_last, sub) for a in (z, z, probe)]
        ok = _same(outs[0], ref) and _same(outs[1], ref) and _same(outs[2], pref) and not torch.equal(ref, pref)
        del outs
    except Exception as e:  # noqa: BLE001  (fail closed: main's schedule)
        ok, err = False, repr(e)[:300]
    if not ok:
        _drop_held(m.decoder, sub, lambda t: t != f)
        for a in (z, z):   # main's held buffers / rings back (and their window first sights met) before a served call
            _decode_sample(m, a, keep_last, None)
    _SUBPASS_OK[key] = bool(ok)
    rep = {"shape": list(z.shape), "keep_last": keep_last, "frames": f, "from_block": k0, "from_res": r0,
           "head_whole": bool(SUB_HEAD_WHOLE), "kept": bool(ok),
           "freed_mib": round(freed / 2**20, 1), "s": round(time.monotonic() - t0, 2), "error": err}
    _SUBPASS_LOG.append(rep)
    print(f"praxis vae decode sub-passes: {rep}", flush=True)
    return ref


def _decode_sample(m, z: Tensor, keep_last: int | None, sub: tuple[int, int] | None) -> Tensor:
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
    _check_untiled(m)
    x = m.post_quant_conv(z)
    cache: list = [None] * m._cached_conv_counts["decoder"]
    plan = None if keep_last is None else _skip_plan(m.decoder, z.shape[2], keep_last)
    skip, lasts = plan if plan is not None else (None, None)
    outs = []
    n = z.shape[2]
    per_latent, start = None, 0
    if DEC_PASS_A and n > 1 and _pass_a_ok(m.decoder, skip):
        h, mid, start = decode_pass_a(m.decoder, x, cache)
        # each latent's slices, contiguous as main's per-latent tensors are (and freed as the latents are done)
        per_latent = [(h[:, :, i: i + 1].contiguous(), mid[:, :, i: i + 1].contiguous()) for i in range(n)]
        del h, mid
        # nothing in this decode reads pass A's caches again (every later pass starts at index ``start``): drop
        # them, releasing the T = n buffers they view (decode_pass_a leaves them as main's for a caller that
        # continues the cache)
        cache[:start] = [None] * start
    for i in range(n):
        idx = [0]
        if skip is not None:
            skip.last = lasts[i]
        lat = None
        if per_latent is not None:
            lat, per_latent[i] = per_latent[i], None
            idx = [start]
        try:
            outs.append(_decoder(m.decoder, x[:, :, i: i + 1], cache, idx, first_chunk=i == 0, skip=skip,
                                 pass_a=lat, sub=sub))
        except _Dead:
            pass
    out = outs[0] if len(outs) == 1 else torch.cat(outs, 2)
    if keep_last is not None:
        if out.shape[2] < keep_last:
            raise ValueError(f"vae decode: {out.shape[2]} frames decoded, {keep_last} asked for")
        out = out[:, :, out.shape[2] - keep_last:]
    if m.config.patch_size is not None:
        out = unpatchify(out, patch_size=m.config.patch_size)
    return torch.clamp(out, min=-1.0, max=1.0)


@torch.no_grad()
def vae_encode_fused(vae: PraxisVae, frames: Tensor) -> Tensor:
    """``PraxisVae.encode`` with the fused conv inputs: bitwise equal. At a shape whose CUDA graph was built and
    kept at warmup (:func:`build_encode_graphs`) and whose frame count PRAXIS_VAE_ENC_GRAPH names (read per call),
    the graph's replay: the same kernels on the same buffers."""
    if _ENC_GRAPHS:
        entry = _ENC_GRAPHS.get(_enc_key(vae, frames))
        if entry and frames.shape[2] in tuple(_praxis_settings.PRAXIS_VAE_ENC_GRAPH or ()):
            return entry.run(frames)
    if frames.is_cuda and frames.dim() == 5 and frames.is_contiguous() and len(_ENC_SEEN) < 64:
        _ENC_SEEN.setdefault(_enc_key(vae, frames), (vae, tuple(frames.shape), frames.dtype, frames.device))
    return _vae_encode_eager(vae, frames)


# ---- CUDA graphs of praxis.vae_encode at its fixed served shapes (idea 162) ----
#
# The encode is a fixed sequence of ~230 (first call) / ~760 (later call) launches whose host cost exceeds the
# GPU work of the 1-frame passes. At warmup (PraxisModel.warmup, after the eager calls that decided every
# first-sight guard and plan), each served shape met there whose frame count PRAXIS_VAE_ENC_GRAPH names is
# captured once: the eager body run three more times on seeded probes, then captured on a side stream into a
# private memory pool (shared by the encode graphs: they never run concurrently and each output is cloned at
# once). The graph is kept only if no guard / plan / derived weight / held buffer changed under capture or replay
# and its replays are torch.equal with the eager body on two probe inputs (A, B, A; the output held from A intact
# after B's replay); a capture error or a mismatch drops it and the shape stays eager (fail closed, logged). A
# served call copies its frames into the graph's static input, replays and returns a clone of the static output
# (the session keeps the latent while later calls replay). Nothing is captured or decided on a served call.

_ENC_GRAPHS: dict = {}        # _enc_key: _EncGraph, or False (capture refused or mismatched: eager)
_ENC_SEEN: dict = {}          # _enc_key: (vae, shape, dtype, device) of the contiguous eager encodes met
_ENC_POOL: list = [None]      # the encode graphs' shared private memory pool
_ENC_STREAM: dict = {}        # device: the encode graphs' capture stream
_ENC_REPORT: list = []        # one dict per build attempt (shape, kept, pool bytes, capture s, error)


def _enc_key(vae, frames: Tensor) -> tuple:
    return (id(vae), tuple(frames.shape), tuple(frames.stride()), frames.dtype, frames.device)


class _EncGraph:
    __slots__ = ("graph", "inp", "out")

    def __init__(self, graph, inp: Tensor, out: Tensor):
        self.graph, self.inp, self.out = graph, inp, out

    def run(self, frames: Tensor) -> Tensor:
        self.inp.copy_(frames)
        self.graph.replay()
        return self.out.clone()


def _tag(v):
    if isinstance(v, Tensor):
        return ("tensor", v.data_ptr(), tuple(v.shape))
    if isinstance(v, (bool, str, int, float, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return tuple(_tag(x) for x in v)
    return (type(v).__name__, id(v))


def _decision_state(model: nn.Module) -> list:
    """Every first-sight guard, plan, derived weight and held buffer of the VAE's fused path (keys and values,
    tensors by address): equal before and after a capture when nothing was decided or allocated under it."""
    attrs = (_BUFS, _CHECKED, _SPLIT, _BATCHED, _OPS, _TAP1_PLANS, _TAP1_W, _FP16, _SC, _SC_W, _CUTLASS_ENC,
             _CUTLASS, _CUTLASS_RB, _AVGADD, _DSG)
    items = []
    for name, m in model.named_modules():
        for a in attrs:
            v = getattr(m, a, None)
            if v is None:
                continue
            if isinstance(v, dict):
                items.append((name, a, tuple(sorted((repr(k), repr(_tag(x))) for k, x in v.items()))))
            else:
                items.append((name, a, repr(_tag(v))))
    for nm, d in (("norm", _NORM_CHECKED), ("s3", _S3_CHECKED)):
        items.append((nm, tuple(sorted((repr(k), bool(x)) for k, x in d.items()))))
    return items


def _probe_frames(shape: tuple, dtype, device, seed: int) -> Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(0, 256, shape, generator=g, device=device, dtype=torch.int32).to(dtype)


def build_encode_graph(vae: PraxisVae, shape: tuple, dtype=torch.float32, device=None) -> dict:
    """Capture ``vae_encode_fused``'s body at ``shape`` (contiguous frames of ``dtype``) and keep the graph if it
    is exact (see above); returns the attempt's report. Warmup only: it synchronizes and allocates."""
    import time
    device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    shape = tuple(int(s) for s in shape)
    a = _probe_frames(shape, dtype, device, 20261215)
    b = _probe_frames(shape, dtype, device, 20261216)
    key = _enc_key(vae, a)
    rep = {"shape": list(shape), "kept": False}
    t0 = time.monotonic()
    try:
        with torch.no_grad():
            static_in = torch.empty_like(a)
            static_in.copy_(a)
            for x in (a, b, static_in):     # first sight decided (warmup's calls); then the planned path
                _vae_encode_eager(vae, x)
            ref_a, ref_b = _vae_encode_eager(vae, a), _vae_encode_eager(vae, b)
            torch.cuda.synchronize(device)
            before = _decision_state(vae.model)
            r0 = torch.cuda.memory_reserved(device)
            graph = torch.cuda.CUDAGraph()
            # one capture stream for every encode graph: the caching allocator reuses a freed block only on the
            # stream that freed it, so a later capture into the shared pool reuses an earlier one's temporaries
            side = _ENC_STREAM.get(device)
            if side is None:
                side = _ENC_STREAM[device] = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                graph.capture_begin(pool=_ENC_POOL[0], capture_error_mode="thread_local")
                try:
                    static_out = _vae_encode_eager(vae, static_in)
                finally:
                    graph.capture_end()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.synchronize(device)
            rep["capture_s"] = round(time.monotonic() - t0, 3)
            rep["pool_bytes"] = int(torch.cuda.memory_reserved(device) - r0)
            if _decision_state(vae.model) != before:
                raise RuntimeError("a guard, plan or held buffer changed under capture")
            entry = _EncGraph(graph, static_in, static_out)
            out_a = entry.run(a)
            out_b = entry.run(b)
            out_a2 = entry.run(a)
            ok = (torch.equal(out_a, ref_a) and torch.equal(out_b, ref_b) and torch.equal(out_a2, ref_a)
                  and out_a.dtype == ref_a.dtype and out_a.shape == ref_a.shape and out_a.stride() == ref_a.stride()
                  and not torch.equal(out_a, out_b))
            if not ok:
                raise RuntimeError("graph replay is not torch.equal with the eager body")
            if _decision_state(vae.model) != before:
                raise RuntimeError("a guard, plan or held buffer changed during replay")
        if _ENC_POOL[0] is None:
            _ENC_POOL[0] = graph.pool()
        _ENC_GRAPHS[key] = entry
        rep["kept"] = True
    except Exception as exc:  # noqa: BLE001  (fail closed: this shape stays eager)
        _ENC_GRAPHS[key] = False
        rep["error"] = f"{type(exc).__name__}: {exc}"[:300]
        try:
            torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001
            pass
    rep["total_s"] = round(time.monotonic() - t0, 3)
    _ENC_REPORT.append(rep)
    print(f"praxis vae_encode graph {rep['shape']}: {'kept' if rep['kept'] else 'eager'}"
          f"{'' if rep['kept'] else ' (' + rep.get('error', '?') + ')'}; pool "
          f"{rep.get('pool_bytes', 0) / 2**20:.1f} MiB, {rep['total_s']:.2f} s", flush=True)
    return rep


def build_encode_graphs(vae: PraxisVae, frame_counts) -> list:
    """Graphs of the contiguous encode shapes met so far (the warmup's eager calls) whose frame count is in
    ``frame_counts``, each attempted once, largest first (a smaller one's capture reuses the blocks the larger
    one's freed in the shared pool); returns their reports."""
    want = set(int(t) for t in (frame_counts or ()))
    todo = sorted(((s, dt, dv) for k, (v, s, dt, dv) in _ENC_SEEN.items()
                   if v is vae and s[2] in want and k not in _ENC_GRAPHS), key=lambda x: (-x[0][2], x[0]))
    return [build_encode_graph(vae, s, dt, dv) for s, dt, dv in todo]


def encode_graph_report() -> list:
    return [dict(r) for r in _ENC_REPORT]


def _vae_encode_eager(vae: PraxisVae, frames: Tensor) -> Tensor:
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    unit = (frames.float() / 255) * 2 - 1
    with _fp16_autocast(unit.device):
        mu = DiagonalGaussianDistribution(encode_latent(vae.model, unit)).mode()
    mean, inv_std = vae._stats(mu.device)
    z = (mu.float() - mean) * inv_std
    return patch(z.to(torch.bfloat16), POLICY_PATCH)


@torch.no_grad()
def vae_decode_video_fused(vae: PraxisVae, latent: Tensor, keep_last: int | None = None) -> Tensor:
    """The float video ``PraxisVae.decode`` casts to uint8, with the fused conv inputs (its last ``keep_last``
    frames when given)."""
    z = unpatch(latent.to(torch.bfloat16), POLICY_PATCH)
    mean, inv_std = vae._stats(z.device)
    z = z / inv_std + mean
    with _fp16_autocast(z.device):
        return decode_sample(vae.model, z, keep_last)


@torch.no_grad()
def vae_decode_fused(vae: PraxisVae, latent: Tensor, keep_last: int | None = None) -> Tensor:
    """``PraxisVae.decode`` with the fused conv inputs: bitwise equal uint8 frames (``[-keep_last:]`` of them when
    given, skipping the decoder work no kept frame depends on)."""
    video = vae_decode_video_fused(vae, latent, keep_last)
    frames = video[0].permute(1, 0, 2, 3).float().mul(0.5).add(0.5).clamp(0, 1)
    return (frames * 255).to(torch.uint8)


ops.implement("praxis.vae_encode", "fused")(vae_encode_fused)
ops.implement("praxis.vae_decode", "fused")(vae_decode_fused)
