"""CUTLASS conv3d fprop with an NCDHW epilogue for the VAE decoder's residual-block conv2 (csrc/vae_cutlass_conv.cu).

A stock CUTLASS 2.x implicit-GEMM mainloop (mma.sync m16n8k16, fp16 in, fp32 accumulate) at K tile 64, cudnn's K
chunk at the decoder's up1 / up2 / up3 shapes, gives cudnn's bits there (the iterator's K tile fixes the k16 chain
into each accumulator; idea 124 S0, job 1697: torch.equal with F.conv3d channels-last on the real activations and
weights at every 3-tap shape with a cache). Its own epilogue rounds each sum to fp16 (the conv's output), adds the
bias and the residual with ``_to_ncdhw_kernel``'s roundings and stores NCDHW, so ``F.conv3d`` + ``_finish_cl`` (the
conv's NDHWC output written, then read back, transposed, biased and added) become one kernel with the same bits.

Built once per machine with ``load_extension`` (no fast-math), on first use (the model's warmup). Which config
serves a (Cin, Cout, buffer shape) is a fixed table (``CONFIGS``); each conv keeps it at a shape only where its first
sight shows it torch.equal with main's channels-last path on the input itself and a seeded probe (vae_fused).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import torch
from torch import Tensor

from ..runtime.extension import load_extension

_ROOT = Path(__file__).resolve().parent   # kernels
CUDA_FLAGS_BASE = ("-O3", "-std=c++20", "--expt-relaxed-constexpr")   # no -use_fast_math (coach note 1202)

# (Cin, Cout, buffer T + 2, H + 2, W + 2) -> config id (csrc/vae_cutlass_conv.cu): the decoder's residual-block conv2
# with a cache (each latent's pass after the first). Configs at K tile 64 only (cudnn's K chunk there).
# ms per conv2 (experiments/czeo/vae_cutlass_s0c.py, jobs 1811 / 1828; sustained, alternating, NVML clocks at the
# 600 W cap), cudnn + _finish_cl -> fused: up2 1.776 -> 1.756 (config 0), up3 1.907 -> 1.829 (config 1). Up block 1
# (1024, 28x104, 2 frames) gains nothing there (0.846 -> 0.849; 0.866 -> 0.855 with the upsampler's residual) and keeps
# main's path; the head (256 -> 12) has no bitwise config.
CONFIGS = {
    (512, 512, 6, 58, 210): 0,     # up block 2, 56x208, 4 frames
    (256, 256, 6, 114, 418): 1,    # up block 3, 112x416, 4 frames
    # the 2-frame decoder sub-passes (PRAXIS_VAE_DEC_SUBPASS = 2, idea 193; K64 keeps the k16 chain at any M)
    (512, 512, 4, 58, 210): 0,     # up block 2, 56x208, 2 frames
    (256, 256, 4, 114, 418): 1,    # up block 3, 112x416, 2 frames
}

_EXT = None
_FAILED = False
BUILD_S = [None]   # seconds the build / load took in this process (cold: compiled; cached: loaded)


def _cutlass_include() -> str | None:
    try:
        import flashinfer
    except Exception:  # noqa: BLE001
        return None
    root = os.path.dirname(flashinfer.__file__)
    for c in sorted(glob.glob(os.path.join(root, "**", "cutlass", "include"), recursive=True)):
        if os.path.exists(os.path.join(c, "cutlass", "conv", "kernel", "default_conv3d_fprop.h")):
            return c
    return None


def ext():
    """The built extension, or None where it cannot be built (no CUTLASS headers / compiler): callers keep main's
    path."""
    global _EXT, _FAILED
    if _EXT is None and not _FAILED:
        inc = _cutlass_include()
        if inc is None:
            _FAILED = True
            return None
        flags = CUDA_FLAGS_BASE + (f"-I{inc}", f"-I{_ROOT / 'csrc'}")
        # torch's JIT cache keys on the listed source, not on included headers: the header's hash in the name
        import hashlib
        tag = hashlib.sha1((_ROOT / "csrc" / "vae_cutlass_conv.cuh").read_bytes()).hexdigest()[:10]
        try:
            import time
            t0 = time.monotonic()
            _EXT = load_extension(f"praxis_vae_cutlass_conv_{tag}", ["csrc/vae_cutlass_conv.cu"], _ROOT,
                                  cuda_flags=flags)
            BUILD_S[0] = time.monotonic() - t0
            print(f"praxis_vae_cutlass_conv: built/loaded in {BUILD_S[0]:.1f} s (no fast-math; {list(flags[:3])})",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"praxis_vae_cutlass_conv: build failed, main's conv path kept: {e!r}"[:500], flush=True)
            _FAILED = True
            return None
    return _EXT


def config_for(buf: Tensor, w16: Tensor) -> int | None:
    return CONFIGS.get((buf.shape[1], w16.shape[0]) + tuple(buf.shape[2:]))


# The encoder's convs (idea 159) at the later / video call's 4-frame chunks: (Cin, Cout, buffer T + 2, H + 2, W + 2)
# -> {site: (epilogue, parts)}. Site "raw": a residual block's conv1 (its channels-last output handed raw to conv2's
# norm); "finish": a conv whose NCDHW output (bias, residual) is _finish_cl's. Epilogue "ndhwc": the parts write one
# channels-last y (main's F.conv3d output, then main's hand-off / _finish_cl); "ncdhw": the parts' epilogue writes the
# finished NCDHW tensor (conv_ncdhw). Parts (offset, channels, config id): one launch per Cout slice of the weight
# into its channel slice of the output, exact tiles where cudnn's pad Cout 160 to 192 / 320 to 384 (or its pinned
# split runs 256 + 64 at L1). K tile = cudnn's K chunk (32 at Cin 16 / 160, 64 at Cin 320): torch.equal with main's
# conv at every input (S0, experiments/czeo/vae149_s0.py, job 2331: real weights and activations, 2 seeds, ring
# windows at offsets 0 and T). ms per conv there (alternating, NVML-sampled at the 600 W cap), main -> this:
#   conv_in 16 -> 160 (NCDHW, no residual)       conv + finish 0.2105 -> 0.1535
#   L0 160 -> 160 conv1 (raw)                    conv 0.887 -> 0.731
#   L0 160 -> 160 conv2 (NCDHW + residual)       conv + finish 0.989 -> 0.782
#   L1 160 -> 320 conv1 (raw; main split)        conv 0.358 -> 0.336
#   L1 320 -> 320 conv1 (raw; main split)        conv 0.705 -> 0.657
#   L1 320 -> 320 conv2 (main split + finish)    conv + finish 0.748 -> 0.686 (the NCDHW epilogue there: 0.692)
# Every conv keeps a plan only where its first sight is torch.equal with main's path (vae_fused._cutlass_enc).
ENC_PLANS = {
    (16, 160, 6, 114, 418): {"finish": ("ncdhw", ((0, 128, 5), (128, 32, 6)))},
    (160, 160, 6, 114, 418): {"raw": ("ndhwc", ((0, 128, 3), (128, 32, 4))),
                              "finish": ("ncdhw", ((0, 128, 3), (128, 32, 4)))},
    (160, 320, 6, 58, 210): {"raw": ("ndhwc", ((0, 256, 3), (256, 64, 7)))},
    (320, 320, 6, 58, 210): {"raw": ("ndhwc", ((0, 256, 0), (256, 64, 8))),
                             "finish": ("ndhwc", ((0, 256, 0), (256, 64, 8)))},
}


def enc_plan_for(buf: Tensor, w16: Tensor, site: str):
    return (ENC_PLANS.get((buf.shape[1], w16.shape[0]) + tuple(buf.shape[2:])) or {}).get(site)


def conv_ndhwc_parts(buf: Tensor, w16: Tensor, parts) -> Tensor | None:
    """``F.conv3d(buf, w16)`` (channels-last fp16 out, no bias) as one launch per part, or None where a part does
    not apply (its output then discarded)."""
    e = ext()
    if e is None:
        return None
    _, _, D, H, W = buf.shape
    y = torch.empty((1, w16.shape[0], D - 2, H - 2, W - 2), device=buf.device, dtype=torch.float16,
                    memory_format=torch.channels_last_3d)
    for n0, nc, cfg in parts:
        if e.conv_ndhwc(buf, w16[n0:n0 + nc], y[:, n0:n0 + nc], cfg) != 0:
            return None
    return y


def conv_ncdhw_parts(buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None, parts) -> Tensor | None:
    """``_finish_cl(F.conv3d(buf, w16), b16, residual)`` as one launch per part (each its channel slice of the
    NCDHW output), or None where a part does not apply."""
    e = ext()
    if e is None:
        return None
    _, _, D, H, W = buf.shape
    out = torch.empty((1, w16.shape[0], D - 2, H - 2, W - 2), device=buf.device, dtype=torch.float16)
    for n0, nc, cfg in parts:
        r = None if residual is None else residual[:, n0:n0 + nc]
        if e.conv_ncdhw(buf, w16[n0:n0 + nc], b16[n0:n0 + nc], r, out[:, n0:n0 + nc], cfg) != 0:
            return None
    return out


def conv_ncdhw(buf: Tensor, w16: Tensor, b16: Tensor, residual: Tensor | None, cfg: int) -> Tensor | None:
    """``_finish_cl(F.conv3d(buf, w16), b16, residual)`` as one kernel: a fresh contiguous NCDHW fp16 tensor, or None
    where the kernel does not apply (nothing launched)."""
    e = ext()
    if e is None:
        return None
    _, _, D, H, W = buf.shape
    out = torch.empty((1, w16.shape[0], D - 2, H - 2, W - 2), device=buf.device, dtype=torch.float16)
    rc = e.conv_ncdhw(buf, w16, b16, residual, out, cfg)
    return out if rc == 0 else None


def conv_ncdhw_rb(buf: Tensor, w16: Tensor, b16: Tensor, g: Tensor, rb: Tensor, cfg: int) -> Tensor | None:
    """``conv_ncdhw(buf, w16, b16, g + rb.view(1, -1, 1, 1, 1), cfg)`` without forming the residual (a 1x1x1
    shortcut's GEMM output ``g`` and its fp16 bias ``rb``; the epilogue rounds g + rb to fp16 as it loads, idea 228),
    or None where it does not apply (nothing launched: configs 0 / 1 only)."""
    e = ext()
    if e is None or not hasattr(e, "conv_ncdhw_rb"):
        return None
    _, _, D, H, W = buf.shape
    out = torch.empty((1, w16.shape[0], D - 2, H - 2, W - 2), device=buf.device, dtype=torch.float16)
    rc = e.conv_ncdhw_rb(buf, w16, b16, g, rb, out, cfg)
    return out if rc == 0 else None
