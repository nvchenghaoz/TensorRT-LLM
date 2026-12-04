# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ModelCore's row-parallel and split-key CSA2 decode indexers (``ops/indexer``,
``csa2_indexer.Sm120Indexer``).

- CPU: the row split and its all-gather bookkeeping, with the padded rows of the last ranks; every
  simulated rank's rows, concatenated, equal one rank scoring every row (PyTorch reference scorer),
  and each publication covers exactly the rank's own rows. The key split deals every source column
  to exactly one rank; every simulated rank's split-key merge equals one rank scoring every key.
- SM120: the Triton paged decode scores against the PyTorch reference; the ModelCore's selections
  (the shared exact decode Top-K and finalize, and the consumer's mapped selection) are exact top-k
  sets of those scores. The key-split scores are the unsplit scores' columns, bitwise, and the
  Triton pack / unpack equal their PyTorch forms. The small-batch CuTe DSL decode Top-K selects
  what the CUDA radix decode Top-K selects.
- 4 SM120 GPUs: the row-parallel route (rows 10 and 16) and the split-key route (rows 1, 4 and 8 over
  10240 positions) with an NCCL all-gather (eager) and the IPC all-gather inside a captured CUDA graph
  (replayed after the visible lengths change) equal one rank scoring every row and key, bitwise.
"""

import importlib
import os
import socket
import traceback
from datetime import timedelta

import pytest
import torch

_TARGET = (
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2"
)
_HEADS = 32
_TOP_K = 512


def _ops(name):
    return importlib.import_module(f"{_TARGET}.ops.indexer.{name}")


def _sm120(device=None) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 12


_needs_sm120 = pytest.mark.skipif(not _sm120(), reason="the row-parallel indexer serves SM120")


# ---- cases ------------------------------------------------------------------------------------------------------


# UE8M0 scale bytes 126..128 (scales 2^-1..2^1): every decoded value is a multiple of 2^-2 of magnitude
# at most 12, so every product is a multiple of 2^-4 and a 128-term q.k dot stays below 2^15: the dot
# is exact in FP32 whatever the summation order, so the kernel and the reference see the same dots.
_SCALE_BYTES = (126, 129)


def _candidates(gen, table, requests, visible, page_size, max_positions, num_pages, width=2048):
    """Candidate rows as the source publishes them: distinct ascending positions that are visible and
    backed (at most ``width``, a random subset), then -1. Every leading valid column scores finite."""
    ref = _ops("reference")
    count = requests.shape[0]
    logical = torch.arange(max_positions)[None, :].expand(count, -1)
    slot = ref.slots(table, requests, page_size, max_positions, num_pages * 64, logical)
    usable = (slot >= 0) & (logical < visible[:, None])
    positions = torch.full((count, width), -1, dtype=torch.int32)
    for r in range(count):
        pool = torch.nonzero(usable[r]).flatten()
        pick = pool[torch.randperm(pool.numel(), generator=gen)[:width]].sort().values
        positions[r, : pick.numel()] = pick.int()
    return positions


def _case(seed, count, page_size, max_positions, candidates, device="cpu"):
    """Packed queries and paged keys (``_SCALE_BYTES``), BF16 * 2^-6 head weights, page-table holes,
    per-row requests and visible lengths, and optional published candidates (``_candidates``)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    requests_n = 3
    cols = -(-max_positions // page_size)
    num_pages = requests_n * cols * page_size // 64 + 2
    codes = torch.randint(0, 256, (num_pages, 64 * 64), dtype=torch.uint8, generator=gen)
    kscale = torch.randint(*_SCALE_BYTES, (num_pages, 64 * 4), dtype=torch.uint8, generator=gen)
    pages = torch.cat((codes, kscale), dim=1).view(num_pages, 64, 1, 68)
    global_pages = num_pages * 64 // page_size
    perm = torch.randperm(global_pages, generator=gen)[: requests_n * cols].view(requests_n, cols)
    table = torch.where(torch.rand((requests_n, cols), generator=gen) < 0.1, -1, perm).int()
    q_data = torch.randint(-128, 128, (count, _HEADS, 64), dtype=torch.int8, generator=gen)
    q_scale = torch.randint(*_SCALE_BYTES, (count, _HEADS, 4), dtype=torch.uint8, generator=gen)
    weights = torch.randn((count, _HEADS), generator=gen).bfloat16().float() * 2.0**-6
    requests = torch.randint(0, requests_n, (count,), generator=gen)
    visible = torch.randint(0, max_positions + 1, (count,), generator=gen)
    visible[0] = max_positions
    if count > 1:
        visible[1] = _TOP_K // 3  # fewer than top_k visible keys: a -1 tail
    positions = None
    if candidates:
        positions = _candidates(gen, table, requests, visible, page_size, max_positions, num_pages)
    tensors = dict(
        q_data=q_data,
        q_scale=q_scale,
        weights=weights,
        pages=pages,
        table=table,
        requests=requests,
        visible=visible,
        positions=positions,
    )
    return {k: (v.to(device) if v is not None else None) for k, v in tensors.items()}


def _width(case, max_positions):
    return case["positions"].shape[1] if case["positions"] is not None else max_positions


def _assert_exact_topk(out, scores, k):
    """``out`` [rows, k] is an exact top-k set of ``scores`` (column positions of dense rows, or the
    candidate positions it maps to through ``positions``) with the CSA2 contract: ascending, -1 tail,
    as many entries as finite scores up to k, and no unselected finite score above a selected one."""
    for r in range(out.shape[0]):
        row = scores[r].float().cpu()
        picked = out[r].long().cpu()
        n = int((picked >= 0).sum())
        assert bool((picked[n:] == -1).all()), r
        sel = picked[:n]
        assert bool((sel[1:] > sel[:-1]).all()), r
        finite = row > float("-inf")
        assert n == min(k, int(finite.sum())), r
        mask = torch.zeros_like(finite)
        mask[sel] = True
        assert bool(finite[sel].all()), r
        if n and bool((finite & ~mask).any()):
            assert row[sel].min() >= row[finite & ~mask].max(), r


def _candidate_columns(selected, positions):
    """Selected candidate positions -> their candidate columns (rows of ascending positions, -1 tail)."""
    cols = selected.clone()
    for r in range(selected.shape[0]):
        n = int((selected[r] >= 0).sum())
        valid = positions[r][positions[r] >= 0].long()
        cols[r, :n] = torch.searchsorted(valid, selected[r, :n].long()).int()
    return cols


# ---- CPU: bookkeeping -------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("b", [9, 10, 16, 37, 128])
def test_row_split_covers_every_row_once(b):
    rowpar = _ops("rowpar")
    tp = 4
    owner = torch.full((b,), -1)
    gathered = []
    for rank in range(tp):
        m, first, live = rowpar.row_split(b, tp, rank)
        assert m == -(-b // tp) and first == rank * m and 0 <= live <= m
        assert bool((owner[first : first + live] == -1).all())
        owner[first : first + live] = rank
        # The rank's local block: its live rows, then padding the gather keeps but [:b] drops.
        local = torch.full((m,), -7)
        local[:live] = torch.arange(first, first + live)
        gathered.append(local)
    assert bool((owner >= 0).all())
    assert torch.equal(torch.cat(gathered)[:b], torch.arange(b))


def _ref_select(scores, out, positions=None, lengths=None):
    ref = _ops("reference")
    out.copy_(ref.select(scores, out.shape[1], positions, lengths))


@pytest.mark.cpu_only
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("b", [9, 10, 16])
def test_rowpar_ranks_concat_equals_single_rank(candidates, b):
    """Every simulated rank's selections, concatenated in rank order, equal one rank's; the padded rows
    are never scored and every row is published exactly once by its owner."""
    rowpar, ref = _ops("rowpar"), _ops("reference")
    page_size, max_positions = 64, 2048
    case = _case(29 + b, b, page_size, max_positions, candidates)
    positions = case["positions"]

    def select(scores, out, first, lengths):
        rows = slice(first, first + out.shape[0])
        assert (lengths is None) == candidates
        _ref_select(scores, out, positions[rows] if candidates else None, lengths)

    common = dict(
        pages=case["pages"],
        table=case["table"],
        requests=case["requests"],
        visible=case["visible"],
        page_size=page_size,
        max_positions=max_positions,
        top_k=_TOP_K,
        row_start=0,
        row_end=b,
        select=select,
        candidates=positions,
        scorer=ref.paged_decode_scores,
    )
    args = (case["q_data"], case["q_scale"], case["weights"])
    single = rowpar.rowpar_decode(*args, tp=1, rank=0, **common)
    assert single.shape == (b, _TOP_K)

    tp = 4
    m = -(-b // tp)
    locals_, published = [], []

    def publish(scores, first, lengths):
        assert scores.dtype == torch.float32 and scores.shape[1] == _width(case, max_positions)
        published.append((first, first + scores.shape[0]))

    for rank in range(tp):

        def gather(local):
            assert local.shape == (m, _TOP_K)
            locals_.append(local.clone())
            return torch.zeros((tp * m, _TOP_K), dtype=torch.int32)

        got = rowpar.rowpar_decode(
            *args, tp=tp, rank=rank, gather=gather, publish=publish, **common
        )
        assert got.shape == (b, _TOP_K)
    torch.testing.assert_close(torch.cat(locals_)[:b], single, rtol=0, atol=0)
    covered = sorted(published)
    assert covered[0][0] == 0 and covered[-1][1] == b
    assert all(a[1] == c[0] for a, c in zip(covered, covered[1:]))

    # The single rank's selection is an exact top-k of the reference scores.
    lengths = torch.empty((b,), dtype=torch.int32) if not candidates else None
    scores = ref.paged_decode_scores(
        *args,
        case["pages"],
        case["table"],
        case["requests"],
        case["visible"],
        page_size,
        max_positions,
        _width(case, max_positions),
        0,
        b,
        positions=positions,
        lengths=lengths,
    )
    if candidates:
        _assert_exact_topk(_candidate_columns(single, positions), scores, _TOP_K)
    else:
        _assert_exact_topk(single, scores, _TOP_K)


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [1000, 4096])
def test_key_split_deals_every_column_once(width):
    scores_mod = _ops("scores")
    tp = 4
    out_width = scores_mod.split_width(width, tp)
    owner = torch.full((width,), -1)
    limits = torch.tensor([0, 1, 63, 64, 65, 300, width - 1, width, width + 5])
    for rank in range(tp):
        source = scores_mod.split_columns(torch.arange(out_width), tp, rank)
        assert bool((source[1:] > source[:-1]).all())
        inside = source[source < width]
        assert bool((owner[inside] == -1).all())
        owner[inside] = rank
        # Each rank's columns below a limit are a prefix of its own columns.
        want = (source[None, :] < limits.clamp(max=width)[:, None]).sum(1).int()
        assert torch.equal(scores_mod.split_lengths(limits, width, tp, rank), want)
    assert bool((owner >= 0).all())


def _splitkey_run(case, b, tp, rank, gather, page_size, max_positions, select, merge):
    positions = case["positions"]
    counts = (positions >= 0).sum(1, dtype=torch.int32) if positions is not None else None
    return _ops("splitkey").splitkey_decode(
        case["q_data"],
        case["q_scale"],
        case["weights"],
        pages=case["pages"],
        table=case["table"],
        requests=case["requests"],
        visible=case["visible"],
        page_size=page_size,
        max_positions=max_positions,
        top_k=_TOP_K,
        row_start=0,
        row_end=b,
        tp=tp,
        rank=rank,
        select=select,
        merge=merge,
        gather=gather,
        candidates=positions,
        counts=counts,
        **({"scorer": _ops("reference").paged_decode_scores} if not case["q_data"].is_cuda else {}),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("b", [1, 4, 8])
def test_splitkey_ranks_merge_equals_single_rank(candidates, b):
    """Every simulated rank's split-key result (reference scores and selection, the PyTorch pack /
    unpack) equals one rank scoring every key of every row."""
    rowpar, ref = _ops("rowpar"), _ops("reference")
    page_size, max_positions, tp = 64, 4096, 4
    case = _case(53 + b, b, page_size, max_positions, candidates)
    if b > 2:
        case["visible"][2] = 100  # visible keys on two ranks only
    positions = case["positions"]

    def single_select(scores, out, first, lengths):
        rows = slice(first, first + out.shape[0])
        _ref_select(scores, out, positions[rows] if candidates else None, lengths)

    single = rowpar.rowpar_decode(
        case["q_data"],
        case["q_scale"],
        case["weights"],
        pages=case["pages"],
        table=case["table"],
        requests=case["requests"],
        visible=case["visible"],
        page_size=page_size,
        max_positions=max_positions,
        top_k=_TOP_K,
        row_start=0,
        row_end=b,
        tp=1,
        rank=0,
        select=single_select,
        candidates=positions,
        scorer=ref.paged_decode_scores,
    )

    def select(scores, out, lengths):
        _ref_select(scores, out, None, lengths)

    def merge(scores, merged_positions, out):
        _ref_select(scores, out, merged_positions)

    packs = []
    for rank in range(tp):

        def record(packed):
            assert packed.shape == (b, 2 * _TOP_K) and packed.dtype == torch.int32
            packs.append(packed.clone())
            return torch.zeros((tp * b, 2 * _TOP_K), dtype=torch.int32)

        _splitkey_run(case, b, tp, rank, record, page_size, max_positions, select, merge)
    full = torch.cat(packs)
    for rank in range(tp):
        got = _splitkey_run(
            case, b, tp, rank, lambda packed: full, page_size, max_positions, select, merge
        )
        assert torch.equal(got, single), rank


# ---- SM120: kernels and the ModelCore's selections --------------------------------------------------------------


def _indexer():
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout

    module = importlib.import_module(f"{_TARGET}.csa2_indexer")
    return module.Sm120Indexer(CSA2Layout((1,), (0,), (0,)), 0, _HEADS, 128)


@_needs_sm120
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("page_size", [64, 128])
def test_paged_decode_scores_and_selection(candidates, page_size):
    scores_mod, ref = _ops("scores"), _ops("reference")
    if not scores_mod.triton_available():
        pytest.skip("no Triton")
    count, max_positions, row0, rows = 7, 4096, 2, 5
    case = _case(11 + page_size, count, page_size, max_positions, candidates, device="cuda")
    width = _width(case, max_positions)
    args = (
        case["q_data"],
        case["q_scale"],
        case["weights"],
        case["pages"],
        case["table"],
        case["requests"],
        case["visible"],
        page_size,
        max_positions,
        width,
        row0,
        rows,
    )
    lengths = None if candidates else torch.empty((rows,), dtype=torch.int32, device="cuda")
    want_lengths = None if candidates else torch.empty_like(lengths)
    got = scores_mod.paged_decode_scores(*args, positions=case["positions"], lengths=lengths)
    want = ref.paged_decode_scores(*args, positions=case["positions"], lengths=want_lengths)
    assert got is not None and got.dtype == torch.float32 and got.shape == (rows, width)
    assert torch.equal(got == float("-inf"), want == float("-inf"))
    # The dots are exact (``_SCALE_BYTES``); what differs is the FP32 head reduction of
    # relu(s_h) * w_h: its order, and whether the kernel contracts products into FMAs. Each side is
    # within H * 2^-24 * sum_h |relu(s_h) * w_h| of the exact sum (the magnitude: the reference with
    # |w|), so they differ by at most twice that.
    finite = want > float("-inf")
    magnitude = ref.paged_decode_scores(
        *args[:2], case["weights"].abs(), *args[3:], positions=case["positions"]
    )
    bound = 2 * _HEADS * 2.0**-24 * magnitude[finite]
    assert bool(((got[finite] - want[finite]).abs() <= bound).all())
    if not candidates:
        assert torch.equal(lengths, want_lengths)

    indexer = _indexer()
    out = torch.empty((rows, _TOP_K), dtype=torch.int32, device="cuda")
    if candidates:
        positions = case["positions"][row0 : row0 + rows].contiguous()
        counts = (positions >= 0).sum(1, dtype=torch.int32)
        indexer.rowpar_candidate_select(got, out, positions, counts)
        _assert_exact_topk(_candidate_columns(out, positions), got, _TOP_K)
    else:
        indexer.rowpar_dense_select(got, out, lengths)
        _assert_exact_topk(out, got, _TOP_K)


@_needs_sm120
@pytest.mark.parametrize("candidates", [False, True])
def test_split_scores_and_pack(candidates):
    """Rank ``rank``'s key-split scores are the unsplit scores of its source columns, bitwise (-inf
    past the source width), with ``split_lengths``; the Triton pack / unpack equal their PyTorch forms."""
    scores_mod, splitkey = _ops("scores"), _ops("splitkey")
    if not scores_mod.triton_available():
        pytest.skip("no Triton")
    count, page_size, max_positions, tp = 8, 64, 4000, 4
    case = _case(5, count, page_size, max_positions, candidates, device="cuda")
    positions = case["positions"]
    counts = (positions >= 0).sum(1, dtype=torch.int32) if candidates else None
    width = _width(case, max_positions)
    args = (
        case["q_data"],
        case["q_scale"],
        case["weights"],
        case["pages"],
        case["table"],
        case["requests"],
        case["visible"],
        page_size,
        max_positions,
        width,
        0,
        count,
    )
    full = scores_mod.paged_decode_scores(*args, positions=positions)
    limits = counts if candidates else case["visible"]
    indexer = _indexer()
    packs = []
    for rank in range(tp):
        lengths = torch.empty((count,), dtype=torch.int32, device="cuda")
        got = scores_mod.paged_decode_scores(
            *args, positions=positions, lengths=lengths, split=(tp, rank), limits=counts
        )
        out_width = scores_mod.split_width(width, tp)
        assert got is not None and got.shape == (count, out_width)
        source = scores_mod.split_columns(torch.arange(out_width, device="cuda"), tp, rank)
        inside = source < width
        assert torch.equal(got[:, inside], full[:, source[inside]])
        assert bool((got[:, ~inside] == float("-inf")).all())
        assert torch.equal(lengths, scores_mod.split_lengths(limits, width, tp, rank))
        local = torch.empty((count, _TOP_K), dtype=torch.int32, device="cuda")
        indexer.splitkey_local_select(got, local, lengths)
        packed = splitkey.pack(got, local, tp, rank, width, positions)
        want = splitkey.pack(
            got.cpu(), local.cpu(), tp, rank, width, positions.cpu() if candidates else None
        )
        assert torch.equal(packed.cpu(), want)
        packs.append(packed)
    gathered = torch.cat(packs)
    merged = splitkey.unpack(gathered, tp, count, _TOP_K)
    want = splitkey.unpack(gathered.cpu(), tp, count, _TOP_K)
    assert all(torch.equal(g.cpu(), w) for g, w in zip(merged, want))


@_needs_sm120
def test_small_decode_select_matches_radix():
    indexer = _indexer()
    if indexer._small_decode_top_k() is None:
        pytest.skip("no CuTe DSL")
    gen = torch.Generator(device="cpu").manual_seed(17)
    # 10240: one long row; 2560 / 2048: a split-key rank's columns and the merge; 4001: padded rows
    for rows, width in ((1, 10240), (8, 2560), (4, 2048), (8, 4001)):
        scores = torch.randn((rows, width), generator=gen).cuda()
        scores[:, ::7] = float("-inf")
        lengths = torch.full((rows,), width, dtype=torch.int32)
        if rows > 1:
            lengths[1] = _TOP_K // 3
        if rows > 2:
            lengths[2] = 0
        lengths = lengths.cuda()
        small = torch.empty((rows, _TOP_K), dtype=torch.int32, device="cuda")
        radix = torch.empty_like(small)
        indexer.rowpar_dense_select(scores, small, lengths, small=True)
        indexer.rowpar_dense_select(scores, radix, lengths)
        assert torch.equal(small, radix), (rows, width)
        beyond = torch.arange(width, device="cuda")[None, :] >= lengths[:, None]
        _assert_exact_topk(small, scores.masked_fill(beyond, float("-inf")), _TOP_K)


# ---- 4 SM120 GPUs: the row-parallel and split-key routes, eager and captured ----------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, route="rowpar"):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TLLM_DISABLE_MPI"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
        device_id=torch.device("cuda", rank),
    )
    ipc = None
    try:
        rowpar, ref = _ops("rowpar"), _ops("reference")
        ipc = importlib.import_module(f"{_TARGET}.ops.comm.ipc")
        try:
            ipc.init_ipc_collectives(group=dist.group.WORLD, hidden=4096, max_rows=128)
        except Exception:  # noqa: BLE001 - no IPC route here: the graph gathers over NCCL
            ipc = None
        with torch.inference_mode():
            if route == "rowpar":
                _rowpar_case(rowpar, ref, ipc, rank, world)
            else:
                _splitkey_case(rowpar, ipc, rank, world)
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if ipc is not None and ipc.ipc_ready():
            ipc.close_ipc_collectives()
        dist.destroy_process_group()


def _rowpar_case(rowpar, ref, ipc, rank, world):
    import torch.distributed as dist

    indexer = _indexer()
    page_size, max_positions = 64, 8192
    for b in (10, 16):  # 10: the last rank holds one live row and two padded ones
        for candidates in (False, True):
            case = _case(7 * b + candidates, b, page_size, max_positions, candidates, device="cuda")
            positions = case["positions"]
            counts = (positions >= 0).sum(1, dtype=torch.int32) if candidates else None

            def select(scores, out, first, lengths):
                if candidates:
                    rows = slice(first, first + out.shape[0])
                    indexer.rowpar_candidate_select(scores, out, positions[rows], counts[rows])
                else:
                    indexer.rowpar_dense_select(scores, out, lengths)

            def nccl_gather(local):
                full = torch.empty(
                    (world * local.shape[0], local.shape[1]), dtype=local.dtype, device=local.device
                )
                dist.all_gather_into_tensor(full, local)
                return full

            def ipc_gather(local):
                full = ipc.ipc_all_gather_rows(local, b) if ipc is not None else None
                return full if full is not None else nccl_gather(local)

            def run(tp, gather):
                return rowpar.rowpar_decode(
                    case["q_data"],
                    case["q_scale"],
                    case["weights"],
                    pages=case["pages"],
                    table=case["table"],
                    requests=case["requests"],
                    visible=case["visible"],
                    page_size=page_size,
                    max_positions=max_positions,
                    top_k=_TOP_K,
                    row_start=0,
                    row_end=b,
                    tp=tp,
                    rank=rank if tp > 1 else 0,
                    select=select,
                    gather=gather,
                    candidates=positions,
                )

            single = run(1, None)
            eager = run(world, nccl_gather)
            assert torch.equal(eager, single), ("eager", b, candidates)
            gathered = torch.empty((world * b, _TOP_K), dtype=torch.int32, device="cuda")
            dist.all_gather_into_tensor(gathered, eager)
            assert all(torch.equal(gathered[r * b : (r + 1) * b], single) for r in range(world))

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if ipc is not None:
                    ipc.note_forward()
                captured = run(world, ipc_gather)
            if ipc is not None:
                ipc.note_forward()  # an eager forward clears the noted stream
            for step in range(3):
                if step:
                    gen = torch.Generator(device="cpu").manual_seed(100 * step + b)
                    visible = torch.randint(0, max_positions + 1, (b,), generator=gen)
                    case["visible"].copy_(visible)
                    if candidates:  # the source would publish for the new visible lengths
                        positions.copy_(
                            _candidates(
                                gen,
                                case["table"].cpu(),
                                case["requests"].cpu(),
                                visible,
                                page_size,
                                max_positions,
                                case["pages"].shape[0],
                            )
                        )
                        counts.copy_((positions >= 0).sum(1, dtype=torch.int32))
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(captured, run(1, None)), ("graph", b, candidates, step)


def _splitkey_case(rowpar, ipc, rank, world):
    import torch.distributed as dist

    indexer = _indexer()
    page_size, max_positions = 64, 10240
    band = (1, 8)
    for b in (1, 4, 8):
        for candidates in (False, True):
            case = _case(3 * b + candidates, b, page_size, max_positions, candidates, device="cuda")
            if candidates:  # long candidate rows: the published candidates of 10240 positions
                gen = torch.Generator(device="cpu").manual_seed(b)
                case["positions"] = _candidates(
                    gen,
                    case["table"].cpu(),
                    case["requests"].cpu(),
                    case["visible"].cpu(),
                    page_size,
                    max_positions,
                    case["pages"].shape[0],
                    width=8192,
                ).cuda()
            positions = case["positions"]
            counts = (positions >= 0).sum(1, dtype=torch.int32) if candidates else None

            def single_select(scores, out, first, lengths):
                if candidates:
                    rows = slice(first, first + out.shape[0])
                    indexer.rowpar_candidate_select(scores, out, positions[rows], counts[rows])
                else:
                    indexer.rowpar_dense_select(scores, out, lengths)

            def single():
                return rowpar.rowpar_decode(
                    case["q_data"],
                    case["q_scale"],
                    case["weights"],
                    pages=case["pages"],
                    table=case["table"],
                    requests=case["requests"],
                    visible=case["visible"],
                    page_size=page_size,
                    max_positions=max_positions,
                    top_k=_TOP_K,
                    row_start=0,
                    row_end=b,
                    tp=1,
                    rank=0,
                    select=single_select,
                    candidates=positions,
                )

            def nccl_gather(local):
                full = torch.empty(
                    (world * local.shape[0], local.shape[1]), dtype=local.dtype, device=local.device
                )
                dist.all_gather_into_tensor(full, local)
                return full

            def ipc_gather(local):
                full = ipc.ipc_all_gather_rows(local, b, band=band) if ipc is not None else None
                return full if full is not None else nccl_gather(local)

            def run(gather):
                return _splitkey_run(
                    case,
                    b,
                    world,
                    rank,
                    gather,
                    page_size,
                    max_positions,
                    indexer.splitkey_local_select,
                    indexer.splitkey_merge,
                )

            want = single()
            eager = run(nccl_gather)
            assert torch.equal(eager, want), ("eager", b, candidates)
            gathered = torch.empty((world * b, _TOP_K), dtype=torch.int32, device="cuda")
            dist.all_gather_into_tensor(gathered, eager)
            assert all(torch.equal(gathered[r * b : (r + 1) * b], want) for r in range(world))

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if ipc is not None:
                    ipc.note_forward()
                captured = run(ipc_gather)
            if ipc is not None:
                ipc.note_forward()  # an eager forward clears the noted stream
            for step in range(3):
                if step:
                    gen = torch.Generator(device="cpu").manual_seed(100 * step + b)
                    visible = torch.randint(0, max_positions + 1, (b,), generator=gen)
                    case["visible"].copy_(visible)
                    if candidates:  # the source would publish for the new visible lengths
                        positions.copy_(
                            _candidates(
                                gen,
                                case["table"].cpu(),
                                case["requests"].cpu(),
                                visible,
                                page_size,
                                max_positions,
                                case["pages"].shape[0],
                                width=8192,
                            )
                        )
                        counts.copy_((positions >= 0).sum(1, dtype=torch.int32))
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(captured, single()), ("graph", b, candidates, step)


def _spawn(route):
    world = 4
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    if any(not _sm120(d) for d in range(world)):
        pytest.skip("the TP decode indexers serve SM120")
    if not _ops("scores").triton_available():
        pytest.skip("no Triton")
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(world, _free_port(), route), nprocs=world, join=True)


def test_rowpar_decode_4gpu():
    _spawn("rowpar")


def test_splitkey_decode_4gpu():
    _spawn("splitkey")
