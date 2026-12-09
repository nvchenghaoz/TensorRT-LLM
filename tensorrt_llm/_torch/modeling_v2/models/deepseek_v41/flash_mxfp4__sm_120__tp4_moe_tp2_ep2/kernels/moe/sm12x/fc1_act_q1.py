# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from FlashInfer flashinfer/fused_moe/cute_dsl/blackwell_sm12x/kernel_moe_mxfp8_mxfp4_fc1_act_q1.py
# at d84335d8 (https://github.com/flashinfer-ai/flashinfer, Apache-2.0), through cz-inference-engine: the swap-AB
# (8, 128) decode tile's loaders and MMA loop with device-side dynamic split-K (split_k.py), weight scales read from
# TensorRT-LLM's 128x4-swizzled tensor (sf128x4_config.py). Only what the fused fc1 + fc2 decode kernel
# (fc12_fused.py) runs as its fc1 phase is kept: this target runs no standalone fc1 kernel.
"""The fc1 phase of the SM12x MXFP8 x MXFP4 decode MoE kernel (fc12_fused.py): ``load_a_sfa_swap``,
``load_b_sfb_swap`` and ``mma_swap`` (the swap-AB (8, 128) tile's TMA loaders and MMA loop, FlashInfer's
code with device-side split-K), and ``make_args``, FlashInfer's argument pack plus the split-K scratch."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import kernel_moe_mxfp8_mxfp4_fc1_act_q1 as _fi_k
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
)

GRANK_A = _fi_k.GRANK_A
unpack = _fi_k.unpack
_DEFAULT_QCFG = _fi_k._DEFAULT_QCFG


@cute.jit
def load_a_sfa_swap(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sU,
    sG,
    sSFU,
    sSFG,
    tile_mnk,
    tile,
    n_gate_off,
    a_full,
    a_empty,
    a_bytes,
    sfa_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    c_begin=0,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    gU_mkl = cute.local_tile(
        tma_tensor_a, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None)
    )
    mG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_a)
    gG_mkl = cute.local_tile(mG, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None))
    tUsU, tUgU = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sU, 0, 2),
        cute.group_modes(gU_mkl, 0, 2),
    )
    tGsG, tGgG = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sG, 0, 2),
        cute.group_modes(gG_mkl, 0, 2),
    )
    gSFU_ml = cute.local_tile(tma_tensor_sfa, (tile_mnk[0], 1), (None, None, None))
    mSFG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_sfa)
    gSFG_ml = cute.local_tile(mSFG, (tile_mnk[0], 1), (None, None, None))
    tUsSFU, tUgSFU = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFU, 0, 2),
        cute.group_modes(gSFU_ml, 0, 2),
    )
    tGsSFG, tGgSFG = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFG, 0, 2),
        cute.group_modes(gSFG_ml, 0, 2),
    )
    for sf_cycle in cutlass.range(c_begin, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_empty + stage, a_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, a_bytes + sfa_bytes)
                cute.copy(
                    tma_atom_a,
                    tUgU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_a,
                    tGgG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tUgSFU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsSFU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tGgSFG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsSFG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    a_phase ^= 1
    return a_phase


@cute.jit
def load_b_sfb_swap(
    tma_atom_b,
    tma_atom_sfb,
    tma_tensor_b,
    tma_tensor_sfb,
    sB,
    sSFB,
    tile_mnk,
    tile,
    b_full,
    b_empty,
    b_bytes,
    sfb_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    b_phase,
    c_begin=0,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    mB = cute.domain_offset((tile.m_offset, 0), tma_tensor_b)
    gB_nkl = cute.local_tile(mB, cute.slice_(tile_mnk, (0, None, None)), (None, None))
    tBsB, tBgB = cpasync.tma_partition(
        tma_atom_b,
        i32(0),
        multicast,
        cute.group_modes(sB, 0, 2),
        cute.group_modes(gB_nkl, 0, 2),
    )
    sf_m_off = (tile.m_offset + tile.group * i32(SF_M_ALIGN - 1)) & i32(-SF_M_ALIGN)
    mSFB = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfb)
    gSFB_nl = cute.local_tile(mSFB, (tile_mnk[1], 1), (None, None, None))
    tBsSFB, tBgSFB = cpasync.tma_partition(
        tma_atom_sfb,
        i32(0),
        multicast,
        cute.group_modes(sSFB, 0, 2),
        cute.group_modes(gSFB_nl, 0, 2),
    )
    for sf_cycle in cutlass.range(c_begin, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            global_sf_stage = sf_cycle * sf_stages + sf_stage
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(b_empty + stage, b_phase)
                tx_bytes = b_bytes
                if cutlass.const_expr(k_in_sf == 0):
                    tx_bytes += sfb_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, tx_bytes)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, tile.n_block, global_sf_stage, 0)],
                        tBsSFB[(None, sf_stage)],
                        tma_bar_ptr=b_full + stage,
                    )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, tile.n_block, global_k_tile)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    b_phase ^= 1
    return b_phase


@cute.jit
def mma_swap(
    tiledmma,
    mma_cfg,
    sf_cfg,
    sU,
    sG,
    sB,
    sSFU,
    sSFG,
    sSFB,
    tile_mn,
    bk,
    acc_dtype,
    a_dtype,
    b_dtype,
    unpack_bits,
    tidx,
    a_full,
    a_empty,
    b_full,
    b_empty,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    b_phase,
):
    """FlashInfer's mma_swap without the activation: the caller applies it after the split-K
    reduction, so this returns both (up, gate) accumulators."""
    bm, bn = tile_mn
    thr = tiledmma.get_slice(tidx)
    tCrU = tiledmma.make_fragment_A(thr.partition_A(sU)[None, None, None, 0])
    tCrG = tiledmma.make_fragment_A(thr.partition_A(sG)[None, None, None, 0])
    tCrB = tiledmma.make_fragment_B(thr.partition_B(sB)[None, None, None, 0])
    shape_c = tiledmma.partition_shape_C((bm, bn))
    acc_u = cute.make_rmem_tensor(shape_c, acc_dtype)
    acc_g = cute.make_rmem_tensor(shape_c, acc_dtype)
    s2r_a = mma_cfg.make_s2r_a(tiledmma, a_dtype, False, unpack_bits)
    s2r_b = mma_cfg.make_s2r_b(tiledmma, b_dtype, False)
    thr_a, thr_b = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
    tCrU_v, tCrG_v, tCrB_v = thr_a.retile(tCrU), thr_a.retile(tCrG), thr_b.retile(tCrB)
    s2r_sfa = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFA_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[0]), 1)
    )
    s2r_sfb = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFB_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[1]), 1)
    )
    thr_sfa, thr_sfb = s2r_sfa.get_slice(tidx), s2r_sfb.get_slice(tidx)
    tCrSFU = sf_cfg.partition_fragment_SFA(cute.slice_(sSFU, (None, None, 0)), thr, tidx)
    tCrSFU_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFU, bk)
    tCrSFG = sf_cfg.partition_fragment_SFA(cute.slice_(sSFG, (None, None, 0)), thr, tidx)
    tCrSFG_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFG, bk)
    tCrSFB = sf_cfg.partition_fragment_SFB(cute.slice_(sSFB, (None, None, 0)), thr, tidx)
    tCrSFB_frg = sf_cfg.make_sfb_ue8m0_view(tCrSFB, bk)
    k_blocks = cute.size(tCrU_v, mode=[2])

    acc_u.fill(0.0)
    acc_g.fill(0.0)
    for _sf_cycle in cutlass.range(0, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                s = (sf_stage * kt_per_pack + k_in_sf) & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_full + s, a_phase)
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFU, (None, None, s))),
                    thr_sfa.retile(tCrSFU),
                )
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFG, (None, None, s))),
                    thr_sfa.retile(tCrSFG),
                )
                cute.arch.mbarrier_wait(b_full + s, b_phase)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        s2r_sfb,
                        thr_sfb.partition_S(cute.slice_(sSFB, (None, None, sf_stage))),
                        thr_sfb.retile(tCrSFB),
                    )
                tUsU_s = thr_a.partition_S(sU)[None, None, None, s]
                tGsG_s = thr_a.partition_S(sG)[None, None, None, s]
                tBsB_s = thr_b.partition_S(sB)[None, None, None, s]
                for k in cutlass.range_constexpr(0, k_blocks):
                    cute.copy(s2r_a, tUsU_s[None, None, k], tCrU_v[None, None, k])
                    cute.copy(s2r_a, tGsG_s[None, None, k], tCrG_v[None, None, k])
                    cute.copy(s2r_b, tBsB_s[None, None, k], tCrB_v[None, None, k])
                unpack(tCrU)
                unpack(tCrG)
                for k_block in cutlass.range_constexpr(0, k_blocks):
                    cute.gemm(
                        tiledmma,
                        acc_u,
                        [tCrU[None, None, k_block], tCrSFU_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_u,
                    )
                    cute.gemm(
                        tiledmma,
                        acc_g,
                        [tCrG[None, None, k_block], tCrSFG_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_g,
                    )
                cute.arch.mbarrier_arrive(a_empty + s)
                cute.arch.mbarrier_arrive(b_empty + s)
                if cutlass.const_expr(s == ab_stages - 1):
                    a_phase ^= 1
                    b_phase ^= 1

    return acc_u, acc_g, a_phase, b_phase


def make_args(
    a_q,
    a_scale,
    b_q,
    b_scale,
    out_q,
    out_sf,
    m_indptr,
    epi_cfg,
    tile,
    split_scratch,
    split_counters,
):
    """FlashInfer's make_args plus the split-K scratch and counters (``split_k.make_workspace``) before the stream."""
    sf = lambda t: from_dlpack(t.contiguous(), assumed_align=16).mark_layout_dynamic()  # noqa: E731
    epi_cfg.check_output(tile, out_q)
    return (
        from_dlpack(a_q).mark_layout_dynamic(),
        from_dlpack(b_q).mark_layout_dynamic(),
        sf(a_scale),
        sf(b_scale),
        from_dlpack(out_q, assumed_align=16).mark_layout_dynamic(),
        sf(out_sf),
        from_dlpack(m_indptr).mark_layout_dynamic(),
        from_dlpack(split_scratch, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(split_counters, assumed_align=16).mark_layout_dynamic(),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
