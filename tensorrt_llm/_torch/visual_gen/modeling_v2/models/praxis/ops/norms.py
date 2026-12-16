"""RMS-norm chains of Praxis-1 as ops; the reference bodies are the PR's torch math.

  praxis.block_rms_norm   the backbone's ``Fp32RMSNorm(x) * s`` (ln_in / ln_out of every block):
                          zero-centred weight, fp32 F.rms_norm, rounded to bf16, times the bf16 block
                          scale s
  praxis.add_block_rms_norm  a residual add and the next block_rms_norm over the rows of the lockstep
                          passes: ``x_new = cat(x_i + d_i)``, ``h = block_rms_norm(x_new)``
                          ("triton": kernels/residual_norm.py, one launch, bitwise equal)
  praxis.expert_rms_norm  the action expert's rms_norm (square in bf16, fp32 mean, eps 1e-4)
  praxis.adaln_norm       AdaLN: ``bf16((1 + scale.float()) * rms_norm(tokens))``
  praxis.tap_norm         the expert's tap features: ``bf16(rms_norm(tap) * tap_norm_scale)``
  praxis.adaln_residual_norm  the expert's residual add and the next AdaLN: ``x_new = x + delta``,
                          ``h = adaln_norm(x_new, scale)`` ("triton": one expert_norm launch, the add as torch's
                          bf16 add with an IEEE add.rn.f32; bitwise equal to the eager add + adaln_norm)
  praxis.tap_norm_frames  tap_norm of an encoder tap's frame rows in the expert order ``[clean | noised]``
                          (``_window_frames``); "triton" reads them in place through a two-segment row map
                          (with ``n_dead``, idea 148: a zero segment of n_dead rows between the two)

"triton" (kernels/rms_norm.py): one kernel per chain with the reference's roundings and
torch's summation order (bitwise equal to the reference); shapes it does not cover take the reference.
"cuda" (block_rms_norm, add_block_rms_norm; kernels/row_norm.py, csrc/row_norm.cu): the same
math with the row in registers (read once), bitwise the "triton" impls; inputs it does not cover take them.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..runtime import ops


def rms_norm(x: Tensor, eps: float = 1e-4) -> Tensor:
    """RMS norm without a weight: the square in the input dtype, the rest in float32."""
    mean_sq = torch.mean(x**2, dim=-1, keepdim=True, dtype=torch.float32)
    return (x.to(torch.float32) * torch.rsqrt(mean_sq + eps)).to(x.dtype)


@ops.op("praxis.block_rms_norm")
def block_rms_norm_ref(x: Tensor, weight: Tensor, s: Tensor, eps: float = 1e-6) -> Tensor:
    w = 1 + weight.float()
    out = F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)
    return out * s


@ops.op("praxis.add_block_rms_norm")
def add_block_rms_norm_ref(xs: list[Tensor], ds: list[Tensor], weight: Tensor, s: Tensor,
                           eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """The residual add and the next norm of one or more ``[1, N_i, C]`` sequences (the lockstep passes):
    ``x_new = cat_i(x_i + d_i)`` and ``h = block_rms_norm(x_new)``, both ``[1, sum N_i, C]`` (the norm is
    per row, so the rows equal each sequence's own)."""
    x_new = torch.cat([x + d for x, d in zip(xs, ds)], dim=1)
    return x_new, block_rms_norm_ref(x_new, weight, s, eps)


@ops.op("praxis.expert_rms_norm")
def expert_rms_norm_ref(x: Tensor, eps: float = 1e-4) -> Tensor:
    return rms_norm(x, eps)


@ops.op("praxis.adaln_norm")
def adaln_norm_ref(tokens: Tensor, scale: Tensor) -> Tensor:
    return ((1 + scale.float()) * rms_norm(tokens)).to(dtype=tokens.dtype)


@ops.op("praxis.tap_norm")
def tap_norm_ref(tap: Tensor, weight: Tensor) -> Tensor:
    return (rms_norm(tap) * weight).to(tap.dtype)


@ops.op("praxis.adaln_residual_norm")
def adaln_residual_norm_ref(x: Tensor, delta: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    """The expert's residual add and the next AdaLN: ``x_new = x + delta``, ``h = adaln_norm(x_new, scale)``."""
    x_new = x + delta
    return x_new, adaln_norm_ref(x_new, scale)


@ops.op("praxis.tap_norm_frames")
def tap_norm_frames_ref(tap: Tensor, weight: Tensor, num_global: int, n_noised: int, n_clean: int,
                        n_dead: int = 0, compact: bool = False) -> Tensor:
    """tap_norm of the frame rows of an encoder tap ``[1, S, C]`` (order ``[global | noised | clean]``, row
    counts) in the expert order ``[clean | noised]``: ``[1, n_clean + n_noised, C]``.

    ``n_dead`` (the encoder's live window, idea 148): the tap leaves out the first n_dead of the n_noised
    noised rows (``[global | noised rows n_dead.. | clean]``); their output rows are tap_norm of zero rows
    (exactly zero), the others the same rows' tap_norm.

    ``compact`` (idea 216): that output without its n_dead zero rows, ``[1, n_clean + n_noised - n_dead, C]``."""
    live = n_noised - n_dead
    noised = tap[:, num_global: num_global + live]
    clean = tap[:, num_global + live: num_global + live + n_clean]
    if n_dead:
        noised = torch.cat([noised.new_zeros(1, n_dead, noised.shape[-1]), noised], dim=1)
    out = tap_norm_ref(torch.cat([clean, noised], dim=1), weight)
    if compact and n_dead:
        out = torch.cat([out[:, :n_clean], out[:, n_clean + n_dead:]], dim=1)
    return out


def _fast(x: Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16


@ops.implement("praxis.block_rms_norm", "triton")
def block_rms_norm_triton(x: Tensor, weight: Tensor, s: Tensor, eps: float = 1e-6) -> Tensor:
    if not _fast(x) or s.dim() != 0 or x.shape[-1] % 4 or weight.shape != x.shape[-1:]:
        return block_rms_norm_ref(x, weight, s, eps)
    from ..kernels.rms_norm import block_rms_norm
    return block_rms_norm(x, weight, s, eps)


_rn = None   # kernels.residual_norm, imported on first use (Triton)


def _residual_kernels():
    global _rn
    if _rn is None:
        from ..kernels import residual_norm
        _rn = residual_norm
    return _rn


def _seqs_ok(xs: list[Tensor], ds: list[Tensor] | None, weight: Tensor, s: Tensor) -> bool:
    """One or two [1, N_i, C] bf16 CUDA row tensors (ds of the same shapes), a contiguous bf16 weight [C]
    on their device and a 0-dim bf16 s: the inputs kernels/residual_norm.py takes."""
    x0 = xs[0]
    if not x0.is_cuda:
        return False
    _residual_kernels()
    n = x0.shape[-1]
    if (len(xs) not in (1, 2) or not x0.is_cuda or not _rn.supported(n) or s.dim() != 0
            or s.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.shape != (n,)
            or weight.stride(0) != 1 or weight.device != x0.device or s.device != x0.device):
        return False
    if ds is not None and (len(ds) != len(xs) or any(d.shape != x.shape for d, x in zip(ds, xs))):
        return False
    return all(_rn.rows_ok(x, n) and x.dim() == 3 for x in xs) and (
        ds is None or all(_rn.rows_ok(d, n) for d in ds))


@ops.implement("praxis.add_block_rms_norm", "triton")
def add_block_rms_norm_triton(xs: list[Tensor], ds: list[Tensor], weight: Tensor, s: Tensor,
                              eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    if not _seqs_ok(xs, ds, weight, s):
        return add_block_rms_norm_ref(xs, ds, weight, s, eps)
    return _rn.residual_norm(xs, weight, s, eps, ds=ds)


_cu = None   # kernels.row_norm (CUDA), imported on first use


def _cuda_kernels():
    global _cu
    if _cu is None:
        from ..kernels import row_norm
        _cu = row_norm
    return _cu


@ops.implement("praxis.block_rms_norm", "cuda")
def block_rms_norm_cuda(x: Tensor, weight: Tensor, s: Tensor, eps: float = 1e-6) -> Tensor:
    """kernels/row_norm.py's register-resident kernel (N = 3072, bf16 s), bitwise the "triton" impl (the same
    reduction order and roundings); any other input takes the "triton" impl."""
    if _fast(x) and s.dim() == 0:
        out = _cuda_kernels().block_rms_norm(x, weight, s, eps)
        if out is not None:
            return out
    return block_rms_norm_triton(x, weight, s, eps)


def residual_norm(xs: list[Tensor], weight: Tensor, s: Tensor, eps: float = 1e-6, **kw):
    """kernels/residual_norm.residual_norm through the CUDA kernel (kernels/row_norm.py) where it covers the
    inputs, else main's Triton kernel; the same arguments, bitwise the same outputs. The caller checked
    :func:`_seqs_ok`."""
    out = _cuda_kernels().residual_norm(xs, weight, s, eps, **kw)
    return out if out is not None else _rn.residual_norm(xs, weight, s, eps, **kw)


@ops.implement("praxis.add_block_rms_norm", "cuda")
def add_block_rms_norm_cuda(xs: list[Tensor], ds: list[Tensor], weight: Tensor, s: Tensor,
                            eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    if not _seqs_ok(xs, ds, weight, s):
        return add_block_rms_norm_ref(xs, ds, weight, s, eps)
    return residual_norm(xs, weight, s, eps, ds=ds)


@ops.implement("praxis.expert_rms_norm", "triton")
def expert_rms_norm_triton(x: Tensor, eps: float = 1e-4) -> Tensor:
    out = None
    if _fast(x):
        from ..kernels.rms_norm import expert_norm
        out = expert_norm(x, None, 0, eps)
    return expert_rms_norm_ref(x, eps) if out is None else out


@ops.implement("praxis.adaln_norm", "triton")
def adaln_norm_triton(tokens: Tensor, scale: Tensor) -> Tensor:
    out = None
    if _fast(tokens) and scale.shape == tokens.shape and scale.dtype in (torch.bfloat16, torch.float32):
        from ..kernels.rms_norm import expert_norm
        out = expert_norm(tokens, scale, 1)
    return adaln_norm_ref(tokens, scale) if out is None else out


@ops.implement("praxis.tap_norm", "triton")
def tap_norm_triton(tap: Tensor, weight: Tensor) -> Tensor:
    out = None
    if _fast(tap) and weight.shape == tap.shape[-1:] and weight.dtype in (torch.bfloat16, torch.float32):
        from ..kernels.rms_norm import expert_norm
        out = expert_norm(tap, weight, 2)
    return tap_norm_ref(tap, weight) if out is None else out


@ops.implement("praxis.adaln_residual_norm", "triton")
def adaln_residual_norm_triton(x: Tensor, delta: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    out = None
    if (_fast(x) and delta.dtype == x.dtype and delta.shape == x.shape and scale.shape == x.shape
            and scale.dtype in (torch.bfloat16, torch.float32) and delta.device == x.device
            and scale.device == x.device):
        from ..kernels.rms_norm import adaln_residual_norm
        out = adaln_residual_norm(x, delta, scale)
    return adaln_residual_norm_ref(x, delta, scale) if out is None else out


@ops.implement("praxis.tap_norm_frames", "triton")
def tap_norm_frames_triton(tap: Tensor, weight: Tensor, num_global: int, n_noised: int, n_clean: int,
                           n_dead: int = 0, compact: bool = False) -> Tensor:
    out = None
    if (_fast(tap) and weight.shape == tap.shape[-1:] and weight.dtype in (torch.bfloat16, torch.float32)
            and weight.device == tap.device and 0 <= n_dead <= n_noised
            and num_global + n_noised - n_dead + n_clean <= tap.shape[-2]):
        from ..kernels.rms_norm import tap_norm_frames
        out = tap_norm_frames(tap, weight, num_global, n_noised, n_clean, n_dead=n_dead, compact=compact)
    # (a fallback runs the reference: real zero rows for the dead ones)
    return tap_norm_frames_ref(tap, weight, num_global, n_noised, n_clean, n_dead, compact) if out is None else out


SERVING = {"praxis.block_rms_norm": "cuda", "praxis.add_block_rms_norm": "cuda",
           "praxis.expert_rms_norm": "triton",
           "praxis.adaln_norm": "triton", "praxis.tap_norm": "triton",
           "praxis.adaln_residual_norm": "triton", "praxis.tap_norm_frames": "triton"}
