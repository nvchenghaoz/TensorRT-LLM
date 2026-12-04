# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode L2 prefetch (ops/prefetch): a hint that must leave every output unchanged.

Claims checked:
* a table covers exactly the planned byte ranges: each contiguous tensor's span from its 128-byte
  line, a row-strided K slice as whole rows, views of an earlier fused tensor listed once;
* the table and speculative-expert kernels write nothing, eagerly, captured and replayed;
* the sites inside a captured forward (fork per site, one join) leave the forward's output bitwise
  that of the same graph without them, stay inactive outside a capture, and record each layer's
  routing for the next replay's site A.
"""

import pytest
import torch

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's kernels are tuned for SM120",
)

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2"


def _mods():
    import importlib

    pf = importlib.import_module(f"{_PKG}.ops.prefetch.l2_prefetch")
    sites = importlib.import_module(f"{_PKG}.ops.prefetch.sites")
    return pf, sites


def _intervals(rows):
    """Byte intervals a plan prefetches (whole rows of strided chunks)."""
    out = []
    for a, nb, nr, st in rows:
        out += [(a + r * st, a + r * st + nb) for r in range(nr)] if nr > 1 else [(a, a + nb)]
    return sorted(out)


@_needs_sm120
def test_table_covers_planned_bytes():
    pf, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(3)
    fused = torch.randn((4096, 1024), generator=g, device="cuda").to(torch.bfloat16)
    other = torch.randn((4096, 1024), generator=g, device="cuda").to(torch.bfloat16)
    small = torch.randn((3000,), generator=g, device="cuda")[3:]  # not line-aligned
    k_slice = other[:, 128:384]  # row-strided
    # Views of the fused weight first, then the fused weight itself (covered by their union).
    rows = pf.plan([fused[:1024], fused[1024:], fused, k_slice, small])
    for a, nb, nr, _ in rows:
        assert nr > 1 or (a % pf.LINE == 0 and 0 < nb <= pf.CHUNK)
    contiguous = [(a, a + nb) for a, nb, nr, _ in rows if nr == 1]
    strided = [r for r in rows if r[2] > 1]
    # The fused weight once, as one merged span, then the small tensor from its line.
    lo = small.data_ptr() - small.data_ptr() % pf.LINE
    merged = []
    for a, b in contiguous:
        if merged and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    assert merged == [
        (fused.data_ptr(), fused.data_ptr() + fused.nbytes),
        (lo, small.data_ptr() + small.nbytes),
    ]
    # The K slice: every row's 512 bytes, nothing between rows.
    row_bytes = k_slice.shape[1] * k_slice.element_size()
    stride = k_slice.stride(0) * k_slice.element_size()
    assert all(nb == row_bytes and st == stride for _, nb, _, st in strided)
    assert _intervals(strided) == [
        (k_slice.data_ptr() + r * stride, k_slice.data_ptr() + r * stride + row_bytes)
        for r in range(k_slice.shape[0])
    ]
    assert pf.plan_bytes(rows) == fused.nbytes + k_slice.numel() * 2 + (merged[1][1] - lo)
    table = pf.build_table([fused[:1024], fused[1024:], fused, k_slice, small], fused.device)
    assert table.tolist() == [list(r) for r in rows]


@_needs_sm120
def test_kernels_write_nothing_eager_and_graph():
    pf, _ = _mods()
    g = torch.Generator(device="cuda").manual_seed(11)
    w1 = torch.randn((4096, 1024), generator=g, device="cuda").to(torch.bfloat16)
    w2 = torch.randn((3000,), generator=g, device="cuda")
    experts = torch.randint(0, 255, (8, 256, 512), generator=g, device="cuda", dtype=torch.uint8)
    scales = torch.randint(0, 255, (8, 256, 16), generator=g, device="cuda", dtype=torch.uint8)
    rec = torch.tensor([9, 9, 10, 17, -1, 13, 9, 200], dtype=torch.int32, device="cuda")
    before = [t.clone() for t in (w1, w2, experts, scales, rec)]
    table = pf.build_table([w1, w2, w1[:, 128:384]], w1.device)

    def run():
        pf.prefetch(table)
        pf.prefetch_experts(rec, rec.numel(), 8, (experts, scales), 3, (scales,))

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(before, (w1, w2, experts, scales, rec)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@_needs_sm120
@torch.no_grad()
def test_sites_capture_replay_bitwise_and_routing_record():
    pf, sites_mod = _mods()
    rows, hidden, top_k, n_local, e0, layers = 32, 1024, 4, 16, 16, 2
    assert sites_mod.spec_experts(rows) > 0  # the speculative experts run at this size
    g = torch.Generator(device="cuda").manual_seed(5)

    def randn(*shape):
        return torch.randn(shape, generator=g, device="cuda").to(torch.bfloat16) / hidden**0.5

    w_attn = [randn(hidden, hidden) for _ in range(layers)]
    w_moe = [randn(hidden, hidden) for _ in range(layers)]
    gates = [randn(n_local * 2, hidden) for _ in range(layers)]
    shared = [randn(hidden, 512) for _ in range(layers)]
    w13 = torch.randint(0, 255, (n_local, 512, 256), generator=g, device="cuda", dtype=torch.uint8)
    s13 = torch.randint(0, 255, (n_local, 512, 8), generator=g, device="cuda", dtype=torch.uint8)
    x = randn(rows, hidden)
    ids = [
        torch.randint(e0, e0 + n_local, (rows, top_k), generator=g, device="cuda").to(torch.int32)
        for _ in range(layers)
    ]
    sites = sites_mod.L2PrefetchSites(x.device, top_k)
    sites.build(
        attn={i: [w_attn[i], w_moe[i]] for i in range(layers)},
        gate={i: [gates[i]] for i in range(layers)},
        gate_shared={i: [gates[i], shared[i][:, :256]] for i in range(layers)},
        experts={i: [w13, s13] for i in range(layers)},
        n_layers=layers,
    )

    def forward(use_sites: bool):
        if use_sites:
            sites.begin(rows, True)
        try:
            h = x
            for i in range(layers):
                h = h @ w_attn[i]
                if use_sites:
                    sites.site_a(i, rows, e0=e0, shared_slice=True)
                h = torch.tanh(h)
                if use_sites:
                    sites.note_routing(i, ids[i])
                h = h @ w_moe[i]
                if use_sites:
                    sites.site_m(i)
        finally:
            if use_sites:
                sites.join()
        return h

    # Eager: never active, nothing forked.
    forward(True)
    assert sites.forks == 0 and not sites.active
    graphs, outs = {}, {}
    for use_sites in (False, True):
        forward(use_sites)  # eager warmup before the capture
        torch.cuda.synchronize()
        graphs[use_sites] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[use_sites]):
            outs[use_sites] = forward(use_sites)
    # Per layer: gate + speculative experts at site A, routing record at site M, and layer 0's
    # site M prefetches layer 1's attention.
    assert sites.forks == 3 * layers + 1 and not sites.active
    for _ in range(2):
        graphs[False].replay()
        graphs[True].replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(outs[True], outs[False], rtol=0, atol=0)
    for i in range(layers):
        assert torch.equal(sites.rec[i, : rows * top_k], ids[i].reshape(-1))
    # The next step's routing lands in the record at the next replay.
    ids[0].copy_(torch.flip(ids[0], (0,)))
    graphs[True].replay()
    torch.cuda.synchronize()
    assert torch.equal(sites.rec[0, : rows * top_k], ids[0].reshape(-1))
    assert pf.plan_bytes(pf.plan([w_attn[0], w_moe[0]])) == 2 * w_attn[0].nbytes
