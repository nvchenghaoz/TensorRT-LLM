# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Ported from the SM120 MoE kernel team's MOSCA kit (one-shot overlapped all-reduce ``ar_ovl1_kernel`` of
# ``ar_sm120_ovl8.py``), built on its PCIe all-reduce ``ar_sm120`` (a GPU's outgoing writes go to one peer at a time).
"""The MoE layer's tensor-parallel all-reduce at 1..128 rows, overlapped with the fused fc1 + fc2 kernel
(``kernels/moe/routed_decode``) it is launched right behind (PDL).

The fused kernel leaves ``GRID_RESERVE`` SMs free, triggers its dependents once its CTAs are resident and raises a
flag per finished 128-column block of y [M, H] (``fc12_fused.NB_FLG``). This kernel runs ``NCH`` CTAs (8 / 20 / 40 by
row count, the kit's tuned map); CTA c owns column blocks [c * CB, (c + 1) * CB) of y and:

  1. waits for those blocks' flags, clears them;
  2. y[t, chunk] = bf16(y + add): the shared expert's bf16 partial folded in (fp32 add, one rounding: the bits of
     ``torch.add(routed, shared)``), so the reduced output is the MoE layer's full sum;
  3. pushes the chunk to peer r+1, r+2, r+3 (one destination at a time), then releases flag[r][c] on each peer;
  4. waits for every peer's flag, out[t, chunk] = bf16(((y0 + y1) + y2) + y3) in fp32: the same bits on every rank.

Each chunk layout has its own receive region, flag row and step row: the row count picks the layout per call, and two
layouts must never share a slot whose parity their independent step counters choose. Flag values advance by
``NPERMAX`` per call (monotonic: CUDA-graph replays and eager calls advance them alike).
"""

# No `from __future__ import annotations`: CuTe DSL reads the annotations (cute.struct fields, Constexpr).
import cuda.bindings.driver as cuda
import cuda.bindings.runtime as cudart
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op

WORLD = 4
THREADS = 256
CTA_MAX = 64
MAX_ROWS = 128  # rows per call (the decode steps the fused MoE chain serves)
NPERMAX = 10  # flag values advance by NPERMAX per call (the kit's constant)
LAYOUTS = (8, 20, 40)  # CTAs per call (column chunks), by row count: the kit's COMB_NCH1_MAP


def layout_for_rows(m: int) -> int:
    """CTAs of a call of m rows (the kit's tuned map 1:8, 2:8, 4:20, 8..128:40; 3 -> 20, 5..7 -> 40)."""
    return 8 if m <= 2 else 20 if m <= 4 else 40


def _asm(ret, args, text, cons, loc, ip):
    return llvm.inline_asm(
        ret, args, text, cons, has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


@dsl_user_op
def ld_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(Int64(addr), loc, ip)], "ld.global.cg.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def st_u32(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [_v(Int64(addr), loc, ip), _v(Int32(v), loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_acquire_sys(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(Int64(addr), loc, ip)],
            "ld.global.acquire.sys.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_acquire_gpu(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(Int64(addr), loc, ip)],
            "ld.global.acquire.gpu.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_release_sys(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(
        None, [_v(Int64(addr), loc, ip), _v(Int32(v), loc, ip)], "st.global.release.sys.b32 [$0], $1;", "l,r",
        loc, ip,
    )  # fmt: skip


@dsl_user_op
def fence_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def bar_sync0(*, loc=None, ip=None):
    _asm(None, [], "bar.sync 0;", "", loc, ip)


@dsl_user_op
def copy16(src: Int64, dst: Int64, *, loc=None, ip=None):
    _asm(
        None, [_v(Int64(x), loc, ip) for x in (src, dst)],
        "{ .reg .b32 a,b,c,d; ld.global.cg.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }",
        "l,l", loc, ip,
    )  # fmt: skip


@dsl_user_op
def add2_16(dst: Int64, a: Int64, b: Int64, *, loc=None, ip=None):
    """dst[0:16 B] = bf16(a + b) over 8 bf16 lanes (fp32 add, one rounding: torch.add's bits)."""
    body = "{ .reg .b32 p<4>, q<4>, t0; .reg .f32 x<2>, y0;"
    body += " ld.global.cg.v4.b32 {p0,p1,p2,p3}, [$1]; ld.global.cg.v4.b32 {q0,q1,q2,q3}, [$2];"
    for k in range(4):
        for reg, op in (("x0", "shl.b32 t0, {v}, 16;"), ("x1", "and.b32 t0, {v}, 0xffff0000;")):
            body += " " + op.format(v=f"p{k}") + f" mov.b32 {reg}, t0;"
            body += " " + op.format(v=f"q{k}") + f" mov.b32 y0, t0; add.rn.f32 {reg}, {reg}, y0;"
        body += f" cvt.rn.bf16x2.f32 p{k}, x1, x0;"
    body += " st.global.v4.b32 [$0], {p0,p1,p2,p3}; }"
    _asm(None, [_v(Int64(x), loc, ip) for x in (dst, a, b)], body, "l,l,l", loc, ip)


@dsl_user_op
def sum4_16(out: Int64, a0: Int64, a1: Int64, a2: Int64, a3: Int64, *, loc=None, ip=None):
    """out[0:16 B] = ((a0 + a1) + a2) + a3 over 8 bf16 lanes, FP32 accumulate, one rounding."""
    body = "{ .reg .b32 p<4>, q<4>, r<4>, s<4>, t<2>; .reg .f32 x<2>, y<2>;"
    body += " ld.global.cg.v4.b32 {p0,p1,p2,p3}, [$1]; ld.global.cg.v4.b32 {q0,q1,q2,q3}, [$2];"
    body += " ld.global.cg.v4.b32 {r0,r1,r2,r3}, [$3]; ld.global.cg.v4.b32 {s0,s1,s2,s3}, [$4];"
    for k in range(4):
        for reg, op in (("x0", "shl.b32 t0, {v}, 16;"), ("x1", "and.b32 t0, {v}, 0xffff0000;")):
            body += " " + op.format(v=f"p{k}") + f" mov.b32 {reg}, t0;"
            for src in ("q", "r", "s"):
                body += (
                    " "
                    + op.format(v=f"{src}{k}")
                    + f" mov.b32 y0, t0; add.rn.f32 {reg}, {reg}, y0;"
                )
        body += f" cvt.rn.bf16x2.f32 p{k}, x1, x0;"
    body += " st.global.v4.b32 [$0], {p0,p1,p2,p3}; }"
    _asm(None, [_v(Int64(x), loc, ip) for x in (out, a0, a1, a2, a3)], body, "l,l,l,l,l", loc, ip)


@cute.jit
def _wait_blocks(bflags: Int64, c, tid, CB: cutlass.Constexpr):
    if tid < CB:
        faddr = bflags + Int64(c * CB + tid) * 4
        while ld_acquire_gpu(faddr) == Int32(0):
            pass
    bar_sync0()
    if tid < CB:
        st_u32(bflags + Int64(c * CB + tid) * 4, Int32(0))


@cute.jit
def _exchange_and_sum(y, out, nv, rank, recv, flags, step, c, tid, pr0, pr1, pr2, pf0, pf1, pf2,
                      RW: cutlass.Constexpr, CW: cutlass.Constexpr, QV: cutlass.Constexpr):  # fmt: skip
    """Steps 3 and 4 for CTA c."""
    SLOT = MAX_ROWS * RW * 4
    parity = step & 1
    fval = (step - 1) * NPERMAX + 1
    slot_off = (Int64(parity) * WORLD + Int64(rank)) * SLOT
    for pp in cutlass.range_constexpr(3):
        q = (rank + (pp + 1)) % WORLD
        idx = q
        if q > rank:
            idx = q - 1
        dst = pr0
        if idx == 1:
            dst = pr1
        if idx == 2:
            dst = pr2
        v = tid
        while v < nv:
            row = v // QV
            o = (Int64(row) * RW + Int64(c * CW) + Int64(v - row * QV) * 4) * 4
            copy16(y + o, dst + slot_off + o)
            v += THREADS
    bar_sync0()
    _flag_and_wait(rank, flags, fval, c, tid, pf0, pf1, pf2)
    _sum_slots(y, out, nv, rank, recv, parity, c, tid, RW, CW, QV)


@cute.jit
def _flag_and_wait(rank, flags, fval, c, tid, pf0, pf1, pf2):
    if tid == 0:
        fence_sys()
        foff = (Int64(rank) * CTA_MAX + Int64(c)) * 4
        st_release_sys(pf0 + foff, fval)
        st_release_sys(pf1 + foff, fval)
        st_release_sys(pf2 + foff, fval)
    if tid < WORLD:
        if tid != rank:
            faddr = flags + (Int64(tid) * CTA_MAX + Int64(c)) * 4
            while ld_acquire_sys(faddr) < fval:
                pass
    bar_sync0()


@cute.jit
def _sum_slots(y, out, nv, rank, recv, parity, c, tid,
               RW: cutlass.Constexpr, CW: cutlass.Constexpr, QV: cutlass.Constexpr):  # fmt: skip
    SLOT = MAX_ROWS * RW * 4
    base = recv + Int64(parity) * WORLD * SLOT
    v = tid
    while v < nv:
        row = v // QV
        o = (Int64(row) * RW + Int64(c * CW) + Int64(v - row * QV) * 4) * 4
        a0 = base + 0 * SLOT + o
        a1 = base + 1 * SLOT + o
        a2 = base + 2 * SLOT + o
        a3 = base + 3 * SLOT + o
        if rank == 0:
            a0 = y + o
        if rank == 1:
            a1 = y + o
        if rank == 2:
            a2 = y + o
        if rank == 3:
            a3 = y + o
        sum4_16(out + o, a0, a1, a2, a3)
        v += THREADS
    bar_sync0()


@cute.kernel
def moe_allreduce_kernel(y: Int64, out: Int64, add: Int64, M: Int32, rank: Int32, recv: Int64, flags: Int64,
                         steps: Int64, pr0: Int64, pr1: Int64, pr2: Int64, pf0: Int64, pf1: Int64, pf2: Int64,
                         bflags: Int64, NCH: cutlass.Constexpr, NBLK: cutlass.Constexpr,
                         RW: cutlass.Constexpr):  # fmt: skip
    tid, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    CB = NBLK // NCH
    CW = RW // NCH
    QV = CW // 4
    nv = M * QV
    step = ld_u32(steps + Int64(c) * 4) + 1
    _wait_blocks(bflags, c, tid, CB)
    v = tid
    while v < nv:
        row = v // QV
        o = (Int64(row) * RW + Int64(c * CW) + Int64(v - row * QV) * 4) * 4
        add2_16(y + o, y + o, add + o)
        v += THREADS
    bar_sync0()
    _exchange_and_sum(
        y, out, nv, rank, recv, flags, step, c, tid, pr0, pr1, pr2, pf0, pf1, pf2, RW, CW, QV
    )
    if tid == 0:
        st_u32(steps + Int64(c) * 4, step)


@cute.jit
def moe_allreduce_launch(y: Int64, out: Int64, add: Int64, M: Int32, rank: Int32, recv: Int64, flags: Int64,
                         steps: Int64, pr0: Int64, pr1: Int64, pr2: Int64, pf0: Int64, pf1: Int64, pf2: Int64,
                         bflags: Int64, NCH: cutlass.Constexpr, NBLK: cutlass.Constexpr, RW: cutlass.Constexpr,
                         stream: cuda.CUstream):  # fmt: skip
    moe_allreduce_kernel(
        y,
        out,
        add,
        M,
        rank,
        recv,
        flags,
        steps,
        pr0,
        pr1,
        pr2,
        pf0,
        pf1,
        pf2,
        bflags,
        NCH,
        NBLK,
        RW,
    ).launch(grid=[NCH, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True)


class MoeAllreduceWorkspace:
    """Load-time state over the TP group of 4: per chunk layout a receive region ``[2 parities][WORLD][MAX_ROWS x H
    bf16]`` and a flag row ``[WORLD][CTA_MAX]`` int32 on every rank (CUDA IPC, mapped by the peers), and a step row
    ``[CTA_MAX]`` int32 of this rank. Collective: every rank of the Mapping's TP group builds it at load, outside any
    capture."""

    def __init__(self, mapping, hidden: int):
        from tensorrt_llm._ipc_utils import IpcMemory

        from ...ops.comm.ipc_comm import _Exchange

        exchange = _Exchange(mapping)
        assert exchange.size == WORLD, "the overlapped MoE all-reduce serves a TP group of 4"
        assert hidden % (128 * LAYOUTS[-1]) == 0, hidden
        self.rank, self.hidden = exchange.rank, int(hidden)
        self.rw = hidden // 2  # 32-bit words per row
        self.nblk = hidden // 128  # the fused kernel's fc2 column blocks
        self.recv_bytes = 2 * WORLD * MAX_ROWS * self.rw * 4
        self.flag_bytes = WORLD * CTA_MAX * 4
        n = len(LAYOUTS)
        self._ipc = [
            IpcMemory(mapping, n * self.recv_bytes, label="dsv41 sm120 MoE all-reduce (recv)"),
            IpcMemory(mapping, n * self.flag_bytes, label="dsv41 sm120 MoE all-reduce (flags)"),
        ]
        for m_, nb in zip(self._ipc, (n * self.recv_bytes, n * self.flag_bytes)):
            (err,) = cudart.cudaMemset(m_.local_ptr, 0, nb)
            assert int(err) == 0, err
        self.steps = torch.zeros(n, CTA_MAX, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        exchange.barrier()
        self._compiled = {}

    def _ptrs(self, k: int):
        recv = self._ipc[0].local_ptr + k * self.recv_bytes
        flags = self._ipc[1].local_ptr + k * self.flag_bytes
        others = [q for q in range(WORLD) if q != self.rank]
        pr = [self._ipc[0].peer_ptrs[q] + k * self.recv_bytes for q in others]
        pf = [self._ipc[1].peer_ptrs[q] + k * self.flag_bytes for q in others]
        return recv, flags, pr, pf

    def launch(self, y: torch.Tensor, add: torch.Tensor, block_flags_ptr: int) -> torch.Tensor:
        """Launch the all-reduce of ``y + add`` ([M, H] bf16 each; ``y`` being written by the fused kernel launched
        just before on this stream, ``add`` ready on it) -> the reduced output [M, H] bf16. ``block_flags_ptr``: the
        fused kernel's column-block flags (``fc12_fused.NB_FLG`` words into its sync workspace). ``y`` is overwritten
        with ``bf16(y + add)``."""
        m = int(y.shape[0])
        assert 0 < m <= MAX_ROWS and y.is_contiguous() and y.shape[1] == self.hidden
        assert (
            add.shape == y.shape and add.is_contiguous() and add.dtype == y.dtype == torch.bfloat16
        )
        out = torch.empty_like(y)
        nch = layout_for_rows(m)
        k = LAYOUTS.index(nch)
        recv, flags, pr, pf = self._ptrs(k)
        args = [
            Int64(y.data_ptr()), Int64(out.data_ptr()), Int64(add.data_ptr()), Int32(m), Int32(self.rank),
            Int64(recv), Int64(flags), Int64(self.steps[k].data_ptr()), *[Int64(p) for p in pr],
            *[Int64(p) for p in pf], Int64(block_flags_ptr),
        ]  # fmt: skip
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        hit = self._compiled.get(nch)
        if (
            hit is None
        ):  # one launch class per layout (compiled at the first call: warmup, before any capture)
            hit = self._compiled[nch] = cute.compile(
                moe_allreduce_launch, *args, nch, self.nblk, self.rw, stream
            )
        hit(*args, stream)
        return out
