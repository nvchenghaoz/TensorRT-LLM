"""Lossless 12-bit re-encoding of the routed fc1 banks for praxis.moe_experts "cuda" (idea 123; coach note 1819).

A storage format, not a quantization: every bf16 weight is kept as its low byte (exponent bit 0 + mantissa)
plus a 4-bit code of its high byte (sign << 3 | (base - magnitude), magnitude = exponent bits 7..1 in the
window [base - 7, base]); the elements outside the window (2.2-2.5e-4 of the encoder banks, at most 13 per
256 x 32 tile: experiments/czeo/moe123/stage0.py, job 1359) are kept exactly in a 16-slot exception list per
tile. csrc/moe_gemm_enc.cu decodes the tile back to the identical bf16 bits in shared memory before the MMA,
so the fc1 GEMM reads 12.06 bits per weight instead of 16 and its output is bitwise moe_gemm.cu's.

The holder's banks are untouched (layout praxis/v2 stays): the encoded copy is derived at attach, on the GPU,
for the encoder tower's MoE layers (12 x 1.52 GB), when settings.PRAXIS_MOE_ENCODED_BANKS is on. Each bank's
copy is proven lossless before it is served: verify() decodes every tile with the kernel's own device
functions and compares every element with the bank; any mismatch (or a tile with more than 16 exceptions,
or too little free memory) leaves that layer on main's bf16 path, logged. Fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..runtime import settings
from ..runtime.extension import load_extension

Tensor = torch.Tensor
_ROOT = Path(__file__).resolve().parents[1]   # the praxis target
CUDA_FLAGS = ("-O3",)   # no -use_fast_math (coach note 1202); the decode is integer-only
ENC_TILE = 12352        # 8192 low bytes + 4096 code bytes + 16 exceptions x 4 bytes, per 256 x 32 B tile
EXC_SLOTS = 16
WINDOW = 8              # magnitudes per code (3 bits) + sign
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_extension("praxis_moe_gemm_enc", ["csrc/moe_gemm_enc.cu"], _ROOT, cuda_flags=CUDA_FLAGS)
        print(f"praxis_moe_gemm_enc: built/loaded with extra_cuda_cflags {list(CUDA_FLAGS)}", flush=True)
    return _EXT


@dataclass
class EncodedBank:
    enc: Tensor        # uint8 [E, num_n * KT, ENC_TILE]
    base: int
    E: int
    H: int
    K: int
    max_exc: int       # most exceptions in one tile


# fc1.data_ptr() -> its proven encoded copy
_BANKS: dict[int, EncodedBank] = {}


def _tile_rows(H: int, device) -> Tensor:
    """Bank row of each tile row, per n-tile: moe_gemm.cu MODE 0's B tile (per warp column g, 32 up rows of
    columns pid_n * 128 + g * 32 + (h & 31), then the 32 gate rows of the same columns)."""
    num_n = H // 128
    r = torch.arange(256, device=device)
    g, h = r >> 6, r & 63
    base = torch.where(h < 32, 0, H) + g * 32 + (h & 31)
    return (torch.arange(num_n, device=device)[:, None] * 128 + base[None, :]).flatten()


def _mag_hist(bank: Tensor) -> Tensor:
    hist = torch.zeros(128, dtype=torch.int64, device=bank.device)
    for e in range(bank.shape[0]):
        hb = (bank[e].view(torch.int16).to(torch.int32) >> 8) & 0x7F
        hist += torch.bincount(hb.flatten(), minlength=128)
    return hist


def _best_base(hist: Tensor) -> int:
    c = torch.cat([hist.new_zeros(1), hist.cumsum(0)]).tolist()
    best, base = -1, WINDOW - 1
    for b in range(WINDOW - 1, 128):
        s = c[b + 1] - c[b + 1 - WINDOW]
        if s > best:
            best, base = s, b
    return base


def _encode_expert(w: Tensor, rows: Tensor, base: int) -> tuple[Tensor, int]:
    """w [2H, K] bf16 -> ([num_n * KT, ENC_TILE] uint8, most exceptions in one tile)."""
    K = w.shape[1]
    num_n, KT = rows.numel() // 256, K // 32
    nt = num_n * KT
    t = w.view(torch.int16)[rows].view(num_n, 256, KT, 32).permute(0, 2, 1, 3).reshape(nt, 256, 32)
    u = t.to(torch.int32) & 0xFFFF
    lo = (u & 0xFF).to(torch.uint8)
    hb = u >> 8
    d = base - (hb & 0x7F)
    ok = (d >= 0) & (d < WINDOW)
    code = torch.where(ok, ((hb >> 7) << 3) | d, torch.zeros_like(d))
    lo_l = lo.view(nt, 256, 2, 16).permute(0, 2, 1, 3).reshape(nt, 8192)
    cv = code.view(nt, 256, 4, 2, 4)
    cb = (cv[:, :, :, 0, :] | (cv[:, :, :, 1, :] << 4)).to(torch.uint8).reshape(nt, 4096)
    bad = ~ok.view(nt, 8192)
    cnt = bad.sum(1)
    max_exc = int(cnt.max())
    exc = torch.full((nt, EXC_SLOTS, 2), -1, dtype=torch.int16, device=w.device)   # (offset, bf16 bits)
    if 0 < max_exc <= EXC_SLOTS:
        ti, off = bad.nonzero(as_tuple=True)   # row-major: by tile, then offset
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(ti.numel(), device=w.device) - start[ti]
        exc[ti, slot, 0] = off.to(torch.int16)
        exc[ti, slot, 1] = t.reshape(nt, 8192)[ti, off]
    return torch.cat([lo_l, cb, exc.view(torch.uint8).reshape(nt, 4 * EXC_SLOTS)], 1), max_exc


def encode_bank(fc1: Tensor) -> tuple[EncodedBank | None, str]:
    """The encoded copy of fc1 [E, 2H, K] bf16 (None and the reason when it cannot be encoded)."""
    if fc1.dtype != torch.bfloat16 or fc1.dim() != 3 or not fc1.is_cuda or not fc1.is_contiguous():
        return None, "not a contiguous cuda bf16 [E, 2H, K] bank"
    E, H2, K = fc1.shape
    H = H2 // 2
    if H2 % 2 or H % 128 or K % 32 or E > 256:
        return None, f"shape {tuple(fc1.shape)} unsupported"
    base = _best_base(_mag_hist(fc1))
    rows = _tile_rows(H, fc1.device)
    num_n, KT = H // 128, K // 32
    enc = torch.empty(E, num_n * KT, ENC_TILE, dtype=torch.uint8, device=fc1.device)
    worst = 0
    for e in range(E):
        tiles, mx = _encode_expert(fc1[e], rows, base)
        worst = max(worst, mx)
        if mx > EXC_SLOTS:
            del enc
            return None, f"expert {e}: a tile has {mx} > {EXC_SLOTS} exceptions"
        enc[e].copy_(tiles)
    return EncodedBank(enc=enc, base=base, E=E, H=H, K=K, max_exc=worst), "ok"


def verify(bank: EncodedBank, fc1: Tensor) -> int:
    """Mismatching elements of decode(bank) vs fc1 over every element (0: lossless). Host sync (attach)."""
    bad = torch.zeros(1, dtype=torch.int64, device=fc1.device)
    ext().verify(bank.enc, fc1, bad, bank.base)
    return int(bad.item())


def register(fc1: Tensor, bank: EncodedBank) -> None:
    _BANKS[fc1.data_ptr()] = bank


def unregister(fc1: Tensor) -> bool:
    return _BANKS.pop(fc1.data_ptr(), None) is not None


def registered() -> int:
    return len(_BANKS)


def clear() -> None:
    _BANKS.clear()


def in_range(T: int) -> bool:
    return any(lo <= T <= hi for lo, hi in settings.PRAXIS_MOE_ENCODED_T)


def lookup(fc1: Tensor, T: int) -> EncodedBank | None:
    """The proven encoded copy of this fc1 when the setting is on and T is in the encoded range."""
    if not _BANKS or not settings.PRAXIS_MOE_ENCODED_BANKS or not in_range(T):
        return None
    return _BANKS.get(fc1.data_ptr())


def l2_hint(T: int) -> bool:
    """The encoded fc1's L2 hints at T (settings.PRAXIS_MOE_ENC_L2 (lo, hi) rows; idea 233): x gathers and act
    stores evict_last, as moe_gemm.cu's fc1 bits L2_A_EL | L2_ST_EL. Cache hints only: the same act bitwise."""
    return any(lo <= T <= hi for lo, hi in settings.PRAXIS_MOE_ENC_L2)


def fc1_swiglu(tokens: Tensor, prep, bank: EncodedBank, top_k: int, pad: int = 32, group_m: int = 16,
               hint: bool = False) -> Tensor:
    """moe_cuda.fc1_swiglu over the encoded bank: bitwise the same act (`hint`: l2_hint's cache hints)."""
    counts, sorted_ids, tinfo, num_m = prep   # moe_cuda.prepare: tinfo is moe_gemm.cu's tile table
    act = torch.empty(sorted_ids.numel(), bank.H, dtype=tokens.dtype, device=tokens.device)
    ext().fc1_swiglu_enc(tokens, bank.enc, act, sorted_ids, counts, tinfo, bank.E, bank.H, bank.base, top_k, pad,
                         num_m, group_m, bool(hint))
    return act


def encode_model(transformer, corrupt: set[str] | None = None, only: set[str] | None = None, log=print) -> dict:
    """Encodes and proves the fc1 bank of every encoder-tower MoE layer (attach time). Tests: `only` limits it to
    those module names; `corrupt` flips one byte of those layers' encoded copies before the proof (the
    fail-closed check). Returns a summary."""
    from ..components.layers import RoutedExperts
    reserve = float(settings.PRAXIS_MOE_ENCODED_RESERVE_GB) * 2**30
    summary = {"served": [], "refused": {}}
    layers = [(name, mod) for name, mod in transformer.named_modules()
              if isinstance(mod, RoutedExperts) and ".encoder." in f".{name}."
              and (only is None or name in only)]
    if not layers:
        log("praxis.moe_experts encoded fc1: no encoder MoE layers", flush=True)
        return summary
    # the memory gate, decided once before any copy: how many layers (the first in tower order) get a copy
    fc1 = layers[0][1].fc1
    need = fc1.shape[0] * (fc1.shape[1] // 256) * (fc1.shape[2] // 32) * ENC_TILE
    torch.cuda.synchronize(fc1.device)
    free, _ = torch.cuda.mem_get_info(fc1.device)
    fit = max(0, int((free - reserve) // need))
    count = min(len(layers), int(settings.PRAXIS_MOE_ENCODED_LAYERS), fit)
    summary["planned"] = count
    log(f"praxis.moe_experts encoded fc1: encoding {count}/{len(layers)} encoder MoE layers (free "
        f"{free / 2**30:.2f} GiB, {need / 2**30:.2f} GiB per copy, reserve {reserve / 2**30:.1f} GiB, "
        f"PRAXIS_MOE_ENCODED_LAYERS {settings.PRAXIS_MOE_ENCODED_LAYERS})", flush=True)
    for i, (name, mod) in enumerate(layers):
        fc1 = mod.fc1
        if i >= count:
            summary["refused"][name] = "layer count (memory gate / PRAXIS_MOE_ENCODED_LAYERS)"
            continue
        bank, why = encode_bank(fc1.data)
        if bank is None:
            summary["refused"][name] = why
            log(f"praxis.moe_experts encoded fc1 {name}: REFUSED ({why}), bf16 path", flush=True)
            continue
        if corrupt and name in corrupt:
            bank.enc.view(-1)[100] ^= 0x01   # a low byte of tile 0 (row 6, k 4)
        bad = verify(bank, fc1.data)
        if bad:
            summary["refused"][name] = f"lossless proof FAILED: {bad} mismatching elements"
            log(f"praxis.moe_experts encoded fc1 {name}: lossless proof FAILED ({bad} of {fc1.numel()} elements "
                "differ), bf16 path", flush=True)
            del bank
            continue
        register(fc1, bank)
        summary["served"].append(name)
        log(f"praxis.moe_experts encoded fc1 {name}: lossless proof passed ({fc1.numel()} elements, 0 mismatches; "
            f"base {bank.base}, max {bank.max_exc} exceptions per tile, {need / 2**30:.2f} GiB)", flush=True)
    torch.cuda.empty_cache()
    summary["encoded"] = len(summary["served"])
    log(f"praxis.moe_experts encoded fc1: {summary['encoded']}/{len(layers)} encoder MoE layers served encoded "
        f"(planned {count}); the others on the bf16 bank", flush=True)
    return summary
