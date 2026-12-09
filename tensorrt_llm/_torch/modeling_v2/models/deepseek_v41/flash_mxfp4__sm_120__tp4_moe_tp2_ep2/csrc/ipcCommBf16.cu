/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// TP all-reduce with a BF16 wire and an FP32 sum, one kernel per call, graph-capturable, over CUDA-IPC slabs on
// PCIe P2P (cz-inference-engine recipes/deepseek_v41/kernels/ipc_bf16.cu), and a byte all-gather on the same slabs.
//
// out = bf16( ((p_0 + p_1) + p_2) + p_3 )   FP32 adds (__fadd_rn) in rank order 0..W-1, ONE round to BF16 (RNE),
// where p_q = bf16(x_q) widened (exact when x is BF16, as the decode o_b and MoE partials are). An FP32 partial
// travels as RNE-BF16(x_q); the sum stays FP32 in rank order with one RNE.
//
// The grid is fixed per workspace: B = (W-1) x C blocks. Flags live in the receiver's slab, one per (round, source
// rank, slot k), each written by exactly one block of one peer. Modes:
//   0 one-shot, one destination per CTA: block b = (dq, c) pushes chunk c of bf16(x) only to peer
//     q = (rank + 1 + dq) % W, slot `rank`; flags (0, rank, c) on q; waits for every peer's (0, p, c); sums
//     sub-range dq of chunk c over slots 0..W-1 into out.
//   1 two-shot, one destination per CTA: block (dq, c) pushes chunk c of shard q into q's slot `rank`; flags; waits
//     for every peer's chunk c; sums chunk c of its own shard (own slot = bf16(x) itself), rounds once, pushes it
//     into q's all-gather slot `rank` (the W-1 blocks of chunk c each redo this cheap local sum, so each still
//     writes one destination; dq == 0 stores it to out); flags (1, rank, c) on q; waits for q's (1, q, c); copies
//     chunk c of shard q from its own all-gather slot q into out.
//   ag (all_gather_bytes): mode 0's map and protocol as a byte copy, out = [x_0 | ... | x_{W-1}].
// Every call kind uses the same per-block epochs (cnt[b] + 1), parity regions and grid, so they interleave in stream
// order: a block's call-e+2 pushes into q's parity region happen only after q's call e+1 (whose blocks wait on this
// rank's call-e+1 flags), so after q finished reading call e. Protocol: ipcProto.cuh.
// Compile WITHOUT --use_fast_math.

#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/ipcComm.h"
#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/ipcProto.cuh"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::ipc_comm
{

namespace
{

constexpr int MAXR = kMaxRanks;
constexpr int NB_MAX = kBf16MaxBlocks;
constexpr int KID = 324; // diagnostic kernel id (czie idea 324)

struct Ptrs
{
    uint4* data[MAXR];     // parity-0 region of every rank (parity 1 follows at + region16)
    uint32_t* flags[MAXR]; // flags of every rank: [2 rounds][MAXR sources][NB_MAX slots]
};

__device__ __forceinline__ int fidx(int round, int src, int k)
{
    return (round * MAXR + src) * NB_MAX + k;
}

__device__ __forceinline__ void unpack8(uint4 u, float v[8])
{
    __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        float2 const f = __bfloat1622float2(h[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack8(float const v[8])
{
    uint4 u;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k)
        h[k] = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
    return u;
}

// Unit i (8 elements) of x on the BF16 wire.
__device__ __forceinline__ uint4 wire8(float const* x, long long i)
{
    float4 const* p = reinterpret_cast<float4 const*>(x) + 2 * i;
    float4 const a = p[0], b = p[1];
    float const v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return pack8(v);
}

__device__ __forceinline__ uint4 wire8(__nv_bfloat16 const* x, long long i)
{
    return reinterpret_cast<uint4 const*>(x)[i];
}

__device__ __forceinline__ void store8(__nv_bfloat16* out, long long i, uint4 w)
{
    reinterpret_cast<uint4*>(out)[i] = w;
}

// The fixed-order FP32 sum of unit i over W slots, one BF16 round; slot `rank` is `mine`.
template <int W>
__device__ __forceinline__ uint4 sum8(uint4 const* slots, long long slot16, long long i, uint4 mine, int rank)
{
    float acc[8], v[8];
#pragma unroll
    for (int p = 0; p < W; ++p)
    {
        uint4 const w = (p == rank) ? mine : __ldcg(slots + static_cast<long long>(p) * slot16 + i);
        unpack8(w, v);
        if (p == 0)
        {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                acc[k] = v[k];
        }
        else
        {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                acc[k] = __fadd_rn(acc[k], v[k]);
        }
    }
    return pack8(acc);
}

template <int W>
__device__ __forceinline__ void wait_peers(
    uint32_t const* ownFlags, int round, int k, uint32_t epoch, unsigned long long timeoutNs, int rank)
{
    int const t = static_cast<int>(threadIdx.x);
    if (t < W && t != rank)
        ipc_proto::wait(ownFlags + fidx(round, t, k), epoch, timeoutNs, KID, rank, t, round * NB_MAX + k);
    __syncthreads();
}

// Copy-in source of sum_bf16 (x on the wire).
template <typename TIn>
struct WireSrc
{
    TIn const* x;

    __device__ __forceinline__ uint4 operator()(long long i) const
    {
        return wire8(x, i);
    }
};

// Modes 0 / 1 (see the file comment) with the copy-in `src(i)` = unit i of this rank's BF16 wire values.
template <int W, int MODE, typename Src>
__global__ void __launch_bounds__(1024) sum_bf16_kernel(Ptrs P, Src src, __nv_bfloat16* __restrict__ out,
    uint32_t* cnt, int rank, int n8, long long region16, int C, unsigned long long timeoutNs, bool triggerEarly)
{
    static_assert(MODE == 0 || MODE == 1, "sum_bf16: modes 0 and 1");
    ipc_proto::pdlEntry(triggerEarly);
    __shared__ uint32_t s_epoch;
    int const b = blockIdx.x;
    if (threadIdx.x == 0)
        s_epoch = cnt[b] + 1u;
    __syncthreads();
    uint32_t const epoch = s_epoch;
    long long const off = ipc_proto::parity(epoch) ? region16 : 0;
    uint4* own = P.data[rank] + off;
    uint32_t const* ownFlags = P.flags[rank];
    int const stride = blockDim.x;
    int const len = MODE != 0 ? n8 / W : n8; // units per slot
    int const dq = b / C, c = b - (b / C) * C;
    int const q = (rank + 1 + dq) % W;       // this block's one destination
    uint4* dst = P.data[q] + off;
    int const per = (len + C - 1) / C;
    int const lo = min(len, c * per), hi = min(len, lo + per);
    // ---- round 0: chunk c (of shard q, two-shot) to rank q, slot `rank`
    for (int i = lo + threadIdx.x; i < hi; i += stride)
        dst[static_cast<long long>(rank) * len + i] = src((MODE == 1 ? static_cast<long long>(q) * len : 0LL) + i);
    __syncthreads();
    if (threadIdx.x == 0)
        ipc_proto::signal(P.flags[q] + fidx(0, rank, c), epoch);
    wait_peers<W>(ownFlags, 0, c, epoch, timeoutNs, rank);
    if (MODE == 0)
    {
        int const sub = (hi - lo + W - 2) / (W - 1);
        int const slo = min(hi, lo + dq * sub), shi = min(hi, slo + sub);
        for (int i = slo + threadIdx.x; i < shi; i += stride)
            store8(out, i, sum8<W>(own, len, i, src(i), rank));
    }
    else
    {
        long long const ag = static_cast<long long>(W) * len; // all-gather slots follow the reduce-scatter slots
        long long const base = static_cast<long long>(rank) * len;
        for (int i = lo + threadIdx.x; i < hi; i += stride)
        {
            uint4 const r = sum8<W>(own, len, i, src(base + i), rank);
            dst[ag + base + i] = r;
            if (dq == 0)
                store8(out, base + i, r);
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            ipc_proto::signal(P.flags[q] + fidx(1, rank, c), epoch);
            ipc_proto::wait(ownFlags + fidx(1, q, c), epoch, timeoutNs, KID, rank, q, NB_MAX + c);
        }
        __syncthreads();
        long long const qb = static_cast<long long>(q) * len;
        for (int i = lo + threadIdx.x; i < hi; i += stride)
            store8(out, qb + i, __ldcg(own + ag + qb + i));
    }
    __syncthreads();
    if (threadIdx.x == 0)
        cnt[b] = epoch;
}

// ag: a one-round byte all-gather, out = [x_0 | x_1 | ... | x_{W-1}] (rank order; bitwise an all_gather).
// len = 16-byte units per rank. Mode 0's map and protocol exactly.
template <int W>
__global__ void __launch_bounds__(1024) ag_bytes_kernel(Ptrs P, uint4 const* __restrict__ x, uint4* __restrict__ out,
    uint32_t* cnt, int rank, int len, long long region16, int C, unsigned long long timeoutNs, bool triggerEarly)
{
    ipc_proto::pdlEntry(triggerEarly);
    __shared__ uint32_t s_epoch;
    int const b = blockIdx.x;
    if (threadIdx.x == 0)
        s_epoch = cnt[b] + 1u;
    __syncthreads();
    uint32_t const epoch = s_epoch;
    long long const off = ipc_proto::parity(epoch) ? region16 : 0;
    uint4 const* own = P.data[rank] + off;
    uint32_t const* ownFlags = P.flags[rank];
    int const stride = blockDim.x;
    int const dq = b / C, c = b - (b / C) * C;
    int const q = (rank + 1 + dq) % W;
    uint4* dst = P.data[q] + off + static_cast<long long>(rank) * len;
    int const per = (len + C - 1) / C;
    int const lo = min(len, c * per), hi = min(len, lo + per);
    for (int i = lo + threadIdx.x; i < hi; i += stride)
        dst[i] = x[i];
    __syncthreads();
    if (threadIdx.x == 0)
        ipc_proto::signal(P.flags[q] + fidx(0, rank, c), epoch);
    wait_peers<W>(ownFlags, 0, c, epoch, timeoutNs, rank);
    int const sub = (hi - lo + W - 2) / (W - 1);
    int const slo = min(hi, lo + dq * sub), shi = min(hi, slo + sub);
#pragma unroll 1
    for (int p = 0; p < W; ++p)
    {
        uint4* o = out + static_cast<long long>(p) * len;
        if (p == rank)
        {
            for (int i = slo + threadIdx.x; i < shi; i += stride)
                o[i] = x[i];
        }
        else
        {
            uint4 const* s = own + static_cast<long long>(p) * len;
            for (int i = slo + threadIdx.x; i < shi; i += stride)
                o[i] = __ldcg(s + i);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        cnt[b] = epoch;
}

__global__ void fill_u32_kernel(uint32_t* p, int n, uint32_t v)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = v;
}

Ptrs makePtrs(Bf16Workspace const& ws)
{
    Ptrs P{};
    for (int q = 0; q < ws.world; ++q)
    {
        P.flags[q] = reinterpret_cast<uint32_t*>(ws.slabs[q]);
        P.data[q] = reinterpret_cast<uint4*>(ws.slabs[q] + kBf16FlagsBytes);
    }
    return P;
}

void checkReady(Bf16Workspace const& ws)
{
    TLLM_CHECK_WITH_INFO(ws.world >= 2 && ws.cnt != nullptr, "ipc_comm bf16: workspace not set up");
}

void checkNumel(Bf16Workspace const& ws, int64_t numel, int32_t mode)
{
    TLLM_CHECK_WITH_INFO(mode == 0 || mode == 1, "ipc_comm bf16: mode %d (0, 1)", mode);
    int64_t cap[2];
    bf16Capacity(ws, cap);
    TLLM_CHECK_WITH_INFO(numel > 0 && numel % (8 * ws.world) == 0 && numel <= cap[mode],
        "ipc_comm bf16: unsupported numel %ld (mode %d)", static_cast<long>(numel), mode);
}

template <int W, int M, typename Src>
cudaError_t launchSum(Bf16Workspace const& ws, Src const& src, __nv_bfloat16* out, int n8, bool pdl,
    bool triggerEarly, cudaStream_t stream)
{
    return ipc_proto::launch(sum_bf16_kernel<W, M, Src>, dim3((W - 1) * ws.chunks), dim3(ws.threads), stream, pdl,
        makePtrs(ws), src, out, ws.cnt, ws.rank, n8, static_cast<long long>(ws.region16), ws.chunks,
        static_cast<unsigned long long>(ws.timeoutNs), triggerEarly);
}

// Dispatch the mode (0 / 1) for one world size and copy-in source.
template <int W, typename Src>
cudaError_t dispatchSum(Bf16Workspace const& ws, Src const& src, __nv_bfloat16* out, int n8, int32_t mode, bool pdl,
    bool triggerEarly, cudaStream_t stream)
{
    return mode == 0 ? launchSum<W, 0, Src>(ws, src, out, n8, pdl, triggerEarly, stream)
                     : launchSum<W, 1, Src>(ws, src, out, n8, pdl, triggerEarly, stream);
}

template <int W, typename TIn>
void preloadSum()
{
    cudaFuncAttributes a;
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, sum_bf16_kernel<W, 0, WireSrc<TIn>>));
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, sum_bf16_kernel<W, 1, WireSrc<TIn>>));
}

template <int W>
void preloadW()
{
    preloadSum<W, float>();
    preloadSum<W, __nv_bfloat16>();
    cudaFuncAttributes a;
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, ag_bytes_kernel<W>));
}

} // namespace

void bf16Capacity(Bf16Workspace const& ws, int64_t out[2])
{
    out[0] = ws.region16 * 8 / ws.world; // one-shot: W slots of n
    out[1] = ws.region16 * 8 / 2;        // two-shot: 2 W slots of n / W
}

void invokeSumBf16(Bf16Workspace const& ws, void const* x, bool xIsFloat, __nv_bfloat16* out, int64_t numel,
    int32_t mode, bool pdl, bool triggerEarly, cudaStream_t stream)
{
    checkReady(ws);
    checkNumel(ws, numel, mode);
    TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0,
        "ipc_comm bf16: x / out must be 16-byte aligned");
    int const n8 = static_cast<int>(numel / 8);
    cudaError_t err = cudaSuccess;
#define IPC_SUM_W(W)                                                                                                   \
    if (xIsFloat)                                                                                                      \
        err = dispatchSum<W>(                                                                                          \
            ws, WireSrc<float>{static_cast<float const*>(x)}, out, n8, mode, pdl, triggerEarly, stream);               \
    else                                                                                                               \
        err = dispatchSum<W>(ws, WireSrc<__nv_bfloat16>{static_cast<__nv_bfloat16 const*>(x)}, out, n8, mode, pdl,     \
            triggerEarly, stream)
    switch (ws.world)
    {
    case 2: IPC_SUM_W(2); break;
    case 4: IPC_SUM_W(4); break;
    case 8: IPC_SUM_W(8); break;
    default: TLLM_CHECK_WITH_INFO(false, "ipc_comm bf16: world size %d", ws.world);
    }
#undef IPC_SUM_W
    TLLM_CUDA_CHECK(err);
}

void invokeAllGatherBytes(Bf16Workspace const& ws, void const* x, void* out, int64_t bytesPerRank, bool pdl,
    bool triggerEarly, cudaStream_t stream)
{
    checkReady(ws);
    TLLM_CHECK_WITH_INFO(bytesPerRank > 0 && bytesPerRank % 16 == 0, "ipc_comm ag: bytes %ld",
        static_cast<long>(bytesPerRank));
    TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0,
        "ipc_comm ag: alignment");
    int64_t const len = bytesPerRank / 16;
    TLLM_CHECK_WITH_INFO(len * ws.world <= ws.region16, "ipc_comm ag: %ld B per rank exceed the parity region",
        static_cast<long>(bytesPerRank));
    auto const* xp = static_cast<uint4 const*>(x);
    auto* op = static_cast<uint4*>(out);
    cudaError_t err = cudaSuccess;
#define IPC_AG_W(W)                                                                                                    \
    err = ipc_proto::launch(ag_bytes_kernel<W>, dim3((W - 1) * ws.chunks), dim3(ws.threads), stream, pdl,             \
        makePtrs(ws), xp, op, ws.cnt, ws.rank, static_cast<int>(len), static_cast<long long>(ws.region16), ws.chunks,  \
        static_cast<unsigned long long>(ws.timeoutNs), triggerEarly)
    switch (ws.world)
    {
    case 2: IPC_AG_W(2); break;
    case 4: IPC_AG_W(4); break;
    case 8: IPC_AG_W(8); break;
    default: TLLM_CHECK_WITH_INFO(false, "ipc_comm ag: world size %d", ws.world);
    }
#undef IPC_AG_W
    TLLM_CUDA_CHECK(err);
}

void bf16SeedEpoch(Bf16Workspace const& ws, uint32_t value)
{
    checkReady(ws);
    fill_u32_kernel<<<4, 256>>>(ws.cnt, NB_MAX, value);
    fill_u32_kernel<<<8, 256>>>(reinterpret_cast<uint32_t*>(ws.slabs[ws.rank]), 2 * MAXR * NB_MAX, value);
    TLLM_CUDA_CHECK(cudaGetLastError());
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
}

void preloadBf16Kernels(int32_t world)
{
    switch (world)
    {
    case 2: preloadW<2>(); break;
    case 4: preloadW<4>(); break;
    case 8: preloadW<8>(); break;
    default: TLLM_CHECK_WITH_INFO(false, "ipc_comm bf16: world size %d", world);
    }
}

} // namespace kernels::ipc_comm

TRTLLM_MV2_NAMESPACE_END
