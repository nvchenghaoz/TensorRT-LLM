"""adaLN modulations of the backbone towers as ops.

  praxis.modulate_rows             x [1, T, C] modulated by per-chunk rows shift / scale [1, R, C]
                                   (``T = R * tokens_per_row``): the encoder's noised and clean
                                   tokens and the decoder input. Reference: the rows expanded with
                                   repeat_interleave, then ``modulate(x, shift, 1 + scale)``.
  praxis.decoder_block_modulation  one decoder block's modulator: the encoder conditioning
                                   cond [1, F, h, w, C] upsampled to the decoder grid (patch ph x pw),
                                   zero rows on the n_reg registers, Linear(C -> 2C), then
                                   ``modulate(x, shift, 1 + scale)``. Reference: that, at full
                                   resolution (the PR's code).
  "triton" (both): no expanded tensors; the decoder op runs the Linear once per distinct row (the
  zero row and the F * h * w encoder rows, 4x fewer GEMM rows) and one Triton kernel modulates every
  token from its source row (kernels/modulate.py), bitwise the eager chain. Given
  ``rows`` (that Linear's output, from praxis.decoder_mod_rows) it skips its own GEMM. Batched (the
  decoder pair, PRAXIS_DECODER_ROW_BATCH): x [B, N, C] (batch stride 0 allowed), cond [B, F, h, w, C],
  rows [B, 1 + F * h * w, 2C]; one launch, sequence b bitwise its own B = 1 call.
  praxis.decoder_block_entry       a decoder block's entry over the lockstep passes: [the previous dense
                                   block's residual add], decoder_block_modulation, then the block's ln_in
                                   (block_rms_norm). "triton": one kernel for both passes
                                   (kernels/residual_norm.py), bitwise equal. "cuda": the same with
                                   kernels/row_norm.py's CUDA kernel where it covers the inputs.
  praxis.decoder_mod_rows          every decoder block's modulator Linear on the low-res rows of one
                                   conditioning: a list of [1, 1 + F * h * w, 2C], one per block.
                                   Reference: one F.linear per block. "packed": one GEMM against the
                                   blocks' weights concatenated at attach ([depth * 2C, C], derived,
                                   not in the holder layout), the blocks' outputs as column views;
                                   torch.equal to the per-block GEMMs at the served shapes
                                   (experiments/czeo/act_probe.py, mod_M1093 / mod_M2185).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..runtime import ops


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """``x * scale + shift`` in float32, rounded to the dtype of ``x``."""
    out = x.float() * scale.float() + shift.float()
    return out.to(x.dtype)


def chunk_rows(rows: Tensor, chunk_tokens: int, num_chunks: int) -> Tensor:
    """Expand row k of ``rows`` ``[1, K, C]`` over the ``chunk_tokens`` tokens of chunk k."""
    return rows[:, :num_chunks].repeat_interleave(chunk_tokens, dim=1)


def upsample_conditioning(cond: Tensor, *, n_reg: int, patch: tuple[int, int]) -> Tensor:
    """The encoder output upsampled to the decoder grid, zero on the registers."""
    ph, pw = patch
    b, cf, h, w, c = cond.shape
    up = cond[:, :, :, None, :, None, :].expand(b, cf, h, ph, w, pw, c)
    up = up.reshape(b, cf * h * ph * w * pw, c)
    return torch.cat([up.new_zeros(b, n_reg, c), up], dim=1)


@ops.op("praxis.modulate_rows")
def modulate_rows_ref(x: Tensor, shift: Tensor, scale: Tensor, tokens_per_row: int) -> Tensor:
    num_rows = shift.shape[1]
    return modulate(x, chunk_rows(shift, tokens_per_row, num_rows), chunk_rows(1 + scale, tokens_per_row, num_rows))


@ops.op("praxis.decoder_block_modulation")
def decoder_block_modulation_ref(x: Tensor, cond: Tensor, weight: Tensor, bias: Tensor, n_reg: int,
                                 patch: tuple[int, int], rows: Tensor | None = None) -> Tensor:
    # rows (the low-res Linear output) is a fast-path input; the reference recomputes at full resolution
    x_mod = upsample_conditioning(cond, n_reg=n_reg, patch=patch)
    shift, scale = F.linear(x_mod, weight, bias).chunk(2, dim=-1)
    return modulate(x, shift, 1 + scale)


def _fast_ok(x: Tensor, *others: Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x.shape[0] == 1 and all(
        t.dtype == torch.bfloat16 for t in others)


def _fast_ok_batched(x: Tensor, *others: Tensor) -> bool:
    """:func:`_fast_ok` for any batch size B >= 1."""
    return x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x.shape[0] >= 1 and all(
        t.dtype == torch.bfloat16 for t in others)


@ops.implement("praxis.modulate_rows", "triton")
def modulate_rows_triton(x: Tensor, shift: Tensor, scale: Tensor, tokens_per_row: int) -> Tensor:
    if not _fast_ok(x, shift, scale) or shift.shape[0] != 1 or x.shape[1] != shift.shape[1] * tokens_per_row:
        return modulate_rows_ref(x, shift, scale, tokens_per_row)
    from ..kernels.modulate import modulate_chunk_rows
    return modulate_chunk_rows(x, shift, scale, tokens_per_row)


def low_res_rows(cond: Tensor) -> Tensor:
    """``[B, 1 + F * h * w, C]`` of cond ``[B, F, h, w, C]``: per sequence a zero row (the registers'
    conditioning), then its cond rows."""
    b, c = cond.shape[0], cond.shape[-1]
    flat = cond.reshape(b, -1, c)
    return torch.cat([flat.new_zeros(b, 1, c), flat], dim=1)


@ops.op("praxis.decoder_mod_rows")
def decoder_mod_rows_ref(cond: Tensor, weights: list[Tensor], biases: list[Tensor],
                         packed: tuple[Tensor, Tensor] | None = None) -> list[Tensor]:
    """Each block's modulator Linear on ``low_res_rows(cond)``: ``[B, 1 + F * h * w, 2C]`` per block
    (cond ``[B, F, h, w, C]``; B = 2 for the batched decoder pair).
    ``packed`` (the weights and biases concatenated over the blocks) is the fast path's input."""
    lo = low_res_rows(cond)
    return [F.linear(lo, w, b) for w, b in zip(weights, biases)]


@ops.implement("praxis.decoder_mod_rows", "packed")
def decoder_mod_rows_packed(cond: Tensor, weights: list[Tensor], biases: list[Tensor],
                            packed: tuple[Tensor, Tensor] | None = None) -> list[Tensor]:
    if packed is None or packed[0].shape[0] != sum(int(w.shape[0]) for w in weights):
        return decoder_mod_rows_ref(cond, weights, biases)
    y = F.linear(low_res_rows(cond), packed[0], packed[1])
    return list(y.split([int(w.shape[0]) for w in weights], dim=-1))


@ops.op("praxis.decoder_block_entry")
def decoder_block_entry_ref(xs: list[Tensor], conds: list[Tensor], weight: Tensor, bias: Tensor, n_reg: int,
                            patch: tuple[int, int], ln_weight: Tensor, s: Tensor, eps: float = 1e-6,
                            rows: list[Tensor] | None = None,
                            ds: list[Tensor] | None = None) -> tuple[Tensor, Tensor]:
    """A decoder block's entry for one or more ``[1, N_i, C]`` sequences (the lockstep passes, sequence i
    modulated by ``conds[i]``): the previous block's residual add ``x + d`` when ``ds`` is given (not
    returned), the block's modulation (praxis.decoder_block_modulation) and its ln_in
    (praxis.block_rms_norm). Returns ``(x_mod, h)``, each ``[1, sum N_i, C]``. ``rows`` (each sequence's
    modulator rows from praxis.decoder_mod_rows) is the fast path's input."""
    from .norms import block_rms_norm_ref
    mods = []
    for i, (x, cond) in enumerate(zip(xs, conds)):
        if ds is not None:
            x = x + ds[i]
        mods.append(decoder_block_modulation_ref(x, cond, weight, bias, n_reg, patch))
    x_mod = torch.cat(mods, dim=1)
    return x_mod, block_rms_norm_ref(x_mod, ln_weight, s, eps)


@ops.implement("praxis.decoder_block_entry", "triton")
def decoder_block_entry_triton(xs: list[Tensor], conds: list[Tensor], weight: Tensor, bias: Tensor, n_reg: int,
                               patch: tuple[int, int], ln_weight: Tensor, s: Tensor, eps: float = 1e-6,
                               rows: list[Tensor] | None = None,
                               ds: list[Tensor] | None = None) -> tuple[Tensor, Tensor]:
    return _decoder_block_entry(xs, conds, weight, bias, n_reg, patch, ln_weight, s, eps, rows, ds, cuda=False)


@ops.implement("praxis.decoder_block_entry", "cuda")
def decoder_block_entry_cuda(xs: list[Tensor], conds: list[Tensor], weight: Tensor, bias: Tensor, n_reg: int,
                             patch: tuple[int, int], ln_weight: Tensor, s: Tensor, eps: float = 1e-6,
                             rows: list[Tensor] | None = None,
                             ds: list[Tensor] | None = None) -> tuple[Tensor, Tensor]:
    """The "triton" impl with the residual-norm kernel of kernels/row_norm.py (CUDA, the row in registers)
    where it covers the inputs: bitwise the same outputs."""
    return _decoder_block_entry(xs, conds, weight, bias, n_reg, patch, ln_weight, s, eps, rows, ds, cuda=True)


def _decoder_block_entry(xs, conds, weight, bias, n_reg, patch, ln_weight, s, eps, rows, ds, *, cuda: bool):
    from . import norms
    ph, pw = patch
    cond = conds[0]
    _, cf, h, w, _ = cond.shape
    nd = n_reg + cf * h * ph * w * pw
    if (len(conds) != len(xs) or not norms._seqs_ok(xs, ds, ln_weight, s) or not _fast_ok(xs[0], weight, bias)
            or any(c.shape != cond.shape or c.dtype != torch.bfloat16 for c in conds) or cond.shape[0] != 1
            or any(x.shape[1] != nd for x in xs) or weight.shape[0] != 2 * xs[0].shape[-1]):
        return decoder_block_entry_ref(xs, conds, weight, bias, n_reg, patch, ln_weight, s, eps, rows, ds)
    want = (1, 1 + cf * h * w, weight.shape[0])
    rs = [r if (r is not None and r.shape == want and r.dtype == torch.bfloat16 and r.stride(-1) == 1)
          else F.linear(low_res_rows(c), weight, bias)
          for r, c in zip(rows if rows is not None else [None] * len(conds), conds)]
    halves = [r.chunk(2, dim=-1) for r in rs]
    kernel = norms.residual_norm if cuda else norms._rn.residual_norm
    return kernel(xs, ln_weight, s, eps, ds=ds, shifts=[hv[0] for hv in halves],
                  scales=[hv[1] for hv in halves], n_reg=n_reg, grid_hw=(h * ph, w * pw),
                  lo_hw=(h, w), patch=(ph, pw))


@ops.implement("praxis.decoder_block_modulation", "triton")
def decoder_block_modulation_triton(x: Tensor, cond: Tensor, weight: Tensor, bias: Tensor, n_reg: int,
                                    patch: tuple[int, int], rows: Tensor | None = None) -> Tensor:
    ph, pw = patch
    nb, cf, h, w, _ = cond.shape
    if (not _fast_ok_batched(x, cond, weight, bias) or x.shape[0] != nb
            or x.shape[1] != n_reg + cf * h * ph * w * pw):
        return decoder_block_modulation_ref(x, cond, weight, bias, n_reg, patch)
    from ..kernels.modulate import modulate_decoder_grid, modulate_decoder_grid_batched
    if rows is None or rows.shape != (nb, 1 + cf * h * w, weight.shape[0]) or rows.stride(-1) != 1:
        rows = F.linear(low_res_rows(cond), weight, bias)
    shift, scale = rows.chunk(2, dim=-1)
    if nb == 1:
        return modulate_decoder_grid(x, shift, scale, n_reg=n_reg, grid_hw=(h * ph, w * pw), lo_hw=(h, w),
                                     patch=(ph, pw))
    # B sequences (PRAXIS_BATCH_GUIDANCE's decoder pair as one batch): one launch, sequence b reads
    # x[b] (batch stride 0 when one input is broadcast) and its own rows; bitwise per sequence
    return modulate_decoder_grid_batched(x, shift, scale, n_reg=n_reg, grid_hw=(h * ph, w * pw),
                                         lo_hw=(h, w), patch=(ph, pw))
