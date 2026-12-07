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

// SM120 decode wo_a for the CSA2 output projection (DeepSeek-V4.1-Flash TP rank: groups x [rank, groupWidth] E4M3,
// the checkpoint's block-32 MXFP8 weight with per-row 1x32 UE8M0 scales), in the structure of
// csa2_mxfp8_low_m_gemm_kernel (csa2LowMGemm.cu):
//  - warp 0 bulk-copies the CTA's 16*RT weight rows x groupWidth/CLUSTER_K columns into shared memory, and the CTA
//    loads their 1x32 scales, BEFORE griddepcontrol.wait (static data); every thread triggers the dependents at start;
//  - after the wait, the CTA applies the BF16 inverse RoPE (byte-equal to mla_rope_inplace's inverse form: fma.rn
//    rotary r_even = fma(c, x, -(ns * y)), r_odd = fma(c, y, ns * x) with ns = -sin, rounded to BF16) and the MXFP8
//    quantization of its K slice for every token, byte-equal to trtllm::mxfp8_quantize (one UE8M0 scale per 32
//    values: cvt.rp of amax * rcp.approx(448), the values times the exact reciprocal of that scale, E4M3 satfinite);
//  - m16n8k32 e4m3 MMAs, C zeroed per 32-k block, acc += d * (ws * xs) in FP32 (ws per weight row and 32-block, xs
//    per token and 32-block), fixed-order warp + cluster (DSMEM) split-K reduction, BF16 out[m, g * rank + r].
// Adapted from the 1x128-activation / 128x128-weight-block kernel of the DeepSeek-V4.1-Flash-1017 SM120 ModelCore:
// the native release stores this weight with 32x32 UE8M0 blocks, read here as stored.

#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/csa2LowMWo.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200)
#define CSA2_LOW_M_WO_ENABLED 1
#else
#define CSA2_LOW_M_WO_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace cg = cooperative_groups;

namespace
{

constexpr int kWoRowPad = 32;

struct WoaParams
{
    __nv_bfloat16 const* o;
    int ldo;
    void const* pos;
    int pos64;
    float const* cs;
    int cs_stride;
    uint8_t const* w;
    uint8_t const* wsc;
    __nv_bfloat16* out;
    int ld_out;
    int M, G, R, GW, head_dim, nope, half_rope;
};

__device__ __forceinline__ uint32_t wo_smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t wo_mapa(uint32_t addr, uint32_t target_rank)
{
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(target_rank));
    return r;
}

__device__ __forceinline__ float wo_pow2(uint32_t e)
{
    return __uint_as_float(e == 0 ? 0x00400000u : (e << 23));
}

__device__ __forceinline__ void wo_mma_e4m3(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}

__device__ __forceinline__ void wo_bulk_g2s(void* dst, void const* src, uint32_t bytes, uint64_t* bar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                     wo_smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(wo_smem_u32(bar))
                 : "memory");
}

__device__ __forceinline__ void wo_mbar_wait(uint64_t* bar, uint32_t parity)
{
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra "
        "WAIT_%=;\n}\n" ::"r"(wo_smem_u32(bar)),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ float wo_rcp_approx_ftz(float a)
{
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

template <int WARPS, int CLUSTER_K, int RT>
__global__ void __launch_bounds__(WARPS * 32) csa2_lowm_wo_a_kernel(WoaParams const p, int red_aliased)
{
#if CSA2_LOW_M_WO_ENABLED
    // Trigger the dependents right after the pre-wait weight staging: the wo_b kernel that follows only stages its
    // own weights before its griddepcontrol.wait, so its staging overlaps this kernel.
    constexpr bool kTriggerAtStart = true;
    constexpr int kThreads = WARPS * 32;
    constexpr int kRows = 16 * RT;
    constexpr int kTile = kRows * 8;
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t bar;
    __shared__ __align__(8) uint64_t red_bar;

    int rank = 0;
    if constexpr (CLUSTER_K > 1)
    {
        rank = static_cast<int>(cg::this_cluster().block_rank());
    }
    int const M = p.M;
    int const tile = blockIdx.x / CLUSTER_K;
    int const row0 = tile * kRows;
    int const g = row0 / p.R;
    int const kc = p.GW / CLUSTER_K;
    int const kc_blocks = kc / 32;
    int const k_begin = rank * kc;
    int const kb_begin = k_begin / 32;
    int const row_stride = kc + kWoRowPad;
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    int const live = kRows * M;

    uint8_t* w_s = smem;                                   // [kRows][row_stride]
    uint8_t* xq_s = w_s + kRows * row_stride;              // [M][kc]
    uint8_t* xs_s = xq_s + M * kc;                         // [M][kc_blocks]
    uint8_t* ws_s = xs_s + ((M * kc_blocks + 15) / 16) * 16; // [kRows][kc_blocks]
    float* cluster_red = reinterpret_cast<float*>(ws_s + ((kRows * kc_blocks + 15) / 16) * 16); // [CLUSTER_K-1][live]
    float* red = red_aliased ? reinterpret_cast<float*>(w_s) : cluster_red + (CLUSTER_K - 1) * live;

    if (threadIdx.x == 0)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(wo_smem_u32(&bar)));
        if (CLUSTER_K > 1 && rank == 0)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(wo_smem_u32(&red_bar)));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(wo_smem_u32(&bar)),
                     "r"(static_cast<uint32_t>(kRows * kc))
                     : "memory");
        if (CLUSTER_K > 1 && rank == 0)
        {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(wo_smem_u32(&red_bar)),
                         "r"(static_cast<uint32_t>((CLUSTER_K - 1) * live * sizeof(float)))
                         : "memory");
        }
    }
    __syncthreads();
    if constexpr (CLUSTER_K > 1)
    {
        asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    }
    // Weight rows and their 1x32 scales do not depend on the producer kernel: stage them before the PDL wait.
    if (warp == 0)
    {
        for (int r = lane; r < kRows; r += 32)
        {
            wo_bulk_g2s(w_s + r * row_stride, p.w + static_cast<int64_t>(row0 + r) * p.GW + k_begin, kc, &bar);
        }
    }
    {
        int const sk = p.GW / 32; // scale bytes per weight row
        for (int t = threadIdx.x; t < kRows * kc_blocks; t += kThreads)
        {
            int const r = t / kc_blocks;
            int const c = t - r * kc_blocks;
            ws_s[t] = p.wsc[static_cast<int64_t>(row0 + r) * sk + kb_begin + c];
        }
    }
    if constexpr (kTriggerAtStart)
    {
        asm volatile("griddepcontrol.launch_dependents;");
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Inverse RoPE + MXFP8 quantization of this CTA's K slice for every token: one thread per 32-value block.
    for (int q = threadIdx.x; q < M * kc_blocks; q += kThreads)
    {
        int const m = q / kc_blocks;
        int const b = q - m * kc_blocks;
        int const kq = k_begin + b * 32; // column within the group
        float v[32];
        {
            uint4 const* src = reinterpret_cast<uint4 const*>(
                p.o + static_cast<int64_t>(m) * p.ldo + static_cast<int64_t>(g) * p.GW + kq);
            uint4 raw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                raw[u] = src[u];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(&raw[u]);
#pragma unroll
                for (int t = 0; t < 4; ++t)
                {
                    float2 const f = __bfloat1622float2(h[t]);
                    v[u * 8 + t * 2] = f.x;
                    v[u * 8 + t * 2 + 1] = f.y;
                }
            }
        }
        int const hd = kq % p.head_dim;
        if (hd >= p.nope)
        {
            int const ci0 = (hd - p.nope) >> 1;
            int64_t const pos = p.pos64 ? static_cast<int64_t>(static_cast<int64_t const*>(p.pos)[m])
                                        : static_cast<int64_t>(static_cast<int const*>(p.pos)[m]);
            float const* cb = p.cs + pos * p.cs_stride;
            float c[16], sn[16];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                float4 const cv = *reinterpret_cast<float4 const*>(cb + ci0 + 4 * u);
                float4 const sv = *reinterpret_cast<float4 const*>(cb + p.half_rope + ci0 + 4 * u);
                c[4 * u] = cv.x;
                c[4 * u + 1] = cv.y;
                c[4 * u + 2] = cv.z;
                c[4 * u + 3] = cv.w;
                sn[4 * u] = sv.x;
                sn[4 * u + 1] = sv.y;
                sn[4 * u + 2] = sv.z;
                sn[4 * u + 3] = sv.w;
            }
#pragma unroll
            for (int t = 0; t < 16; ++t)
            {
                float const xe = v[2 * t];
                float const xo = v[2 * t + 1];
                float const ns = -sn[t];
                float const re = __fmaf_rn(c[t], xe, -__fmul_rn(ns, xo));
                float const ro = __fmaf_rn(c[t], xo, __fmul_rn(ns, xe));
                v[2 * t] = __bfloat162float(__float2bfloat16_rn(re));
                v[2 * t + 1] = __bfloat162float(__float2bfloat16_rn(ro));
            }
        }
        float amax = 0.f;
#pragma unroll
        for (int t = 0; t < 32; ++t)
        {
            amax = fmaxf(amax, fabsf(v[t]));
        }
        float const sf = amax * wo_rcp_approx_ftz(448.0f);
        __nv_fp8_e8m0 code;
        code.__x = __nv_cvt_float_to_e8m0(sf, __NV_SATFINITE, cudaRoundPosInf);
        // quantization.cuh exp2f_rcp: exact reciprocal of the UE8M0 scale, no subnormal flush.
        float const out_scale
            = amax != 0.f ? (code.__x == 0 ? 1.0f : exp2f(127.0f - static_cast<float>(code.__x))) : 0.0f;
        uint32_t packed[8];
#pragma unroll
        for (int t = 0; t < 8; ++t)
        {
            __nv_fp8x2_e4m3 const lo(make_float2(v[4 * t] * out_scale, v[4 * t + 1] * out_scale));
            __nv_fp8x2_e4m3 const hi(make_float2(v[4 * t + 2] * out_scale, v[4 * t + 3] * out_scale));
            packed[t] = static_cast<uint32_t>(lo.__x) | (static_cast<uint32_t>(hi.__x) << 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(xq_s + m * kc + b * 32);
        dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
        xs_s[m * kc_blocks + b] = code.__x;
    }
    __syncthreads();

    int const gq = lane >> 2;
    int const j = lane & 3;
    int const col0 = 2 * j;
    int const bps = kc_blocks / WARPS;
    float acc[RT][4] = {};
    wo_mbar_wait(&bar, 0);
#pragma unroll 2
    for (int i = 0; i < bps; ++i)
    {
        int const b = warp * bps + i;
        uint2 const xb
            = gq < M ? *reinterpret_cast<uint2 const*>(xq_s + gq * kc + b * 32 + 8 * j) : make_uint2(0, 0);
        float const xs0 = col0 < M ? wo_pow2(xs_s[col0 * kc_blocks + b]) : 0.f;
        float const xs1 = col0 + 1 < M ? wo_pow2(xs_s[(col0 + 1) * kc_blocks + b]) : 0.f;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
        {
            uint8_t const* wa_s = w_s + (16 * rt + gq) * row_stride + 8 * j + b * 32;
            uint2 const wa = *reinterpret_cast<uint2 const*>(wa_s);
            uint2 const wb = *reinterpret_cast<uint2 const*>(wa_s + 8 * row_stride);
            float const wsa = wo_pow2(ws_s[(16 * rt + gq) * kc_blocks + b]);
            float const wsb = wo_pow2(ws_s[(16 * rt + gq + 8) * kc_blocks + b]);
            float d[4];
            wo_mma_e4m3(d, wa.x, wb.x, wa.y, wb.y, xb.x, xb.y);
            acc[rt][0] += d[0] * (wsa * xs0);
            acc[rt][1] += d[1] * (wsa * xs1);
            acc[rt][2] += d[2] * (wsb * xs0);
            acc[rt][3] += d[3] * (wsb * xs1);
        }
    }
    asm volatile("griddepcontrol.launch_dependents;");
    if (red_aliased)
    {
        __syncthreads();
    }
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
    {
        int const ra = 16 * rt + gq;
        red[warp * kTile + ra * 8 + col0] = acc[rt][0];
        red[warp * kTile + ra * 8 + col0 + 1] = acc[rt][1];
        red[warp * kTile + (ra + 8) * 8 + col0] = acc[rt][2];
        red[warp * kTile + (ra + 8) * 8 + col0 + 1] = acc[rt][3];
    }
    __syncthreads();
    if constexpr (CLUSTER_K > 1)
    {
        asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    if (CLUSTER_K == 1 || rank == 0)
    {
        if constexpr (CLUSTER_K > 1)
        {
            uint32_t ready = 0;
            while (!ready)
            {
                asm volatile(
                    "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                    " selp.u32 %0, 1, 0, p;\n}\n"
                    : "=r"(ready)
                    : "r"(wo_smem_u32(&red_bar))
                    : "memory");
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < live; idx += kThreads)
        {
            int const r = idx / M;
            int const m = idx - r * M;
            float total = 0.f;
#pragma unroll
            for (int ww = 0; ww < WARPS; ++ww)
            {
                total += red[ww * kTile + r * 8 + m];
            }
#pragma unroll
            for (int c = 1; c < CLUSTER_K; ++c)
            {
                total += cluster_red[(c - 1) * live + idx];
            }
            p.out[static_cast<int64_t>(m) * p.ld_out + row0 + r] = __float2bfloat16_rn(total);
        }
    }
    else
    {
        uint32_t const remote_bar = wo_mapa(wo_smem_u32(&red_bar), 0);
        uint32_t const remote_dst = wo_mapa(wo_smem_u32(cluster_red + (rank - 1) * live), 0);
        for (int idx = threadIdx.x; idx < live; idx += kThreads)
        {
            int const r = idx / M;
            int const m = idx - r * M;
            float s = 0.f;
#pragma unroll
            for (int ww = 0; ww < WARPS; ++ww)
            {
                s += red[ww * kTile + r * 8 + m];
            }
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(
                             remote_dst + idx * 4),
                         "r"(__float_as_uint(s)), "r"(remote_bar)
                         : "memory");
        }
    }
    __syncthreads();
#endif
}

size_t woaSmemBytes(int warps, int ck, int rt, int m, int gw)
{
    int const kc = gw / ck;
    int const kc_blocks = kc / 32;
    size_t const rows = 16 * rt;
    size_t const w_bytes = rows * (kc + kWoRowPad);
    size_t const red_bytes = static_cast<size_t>(warps) * rows * 8 * sizeof(float);
    bool const aliased = red_bytes <= w_bytes;
    return w_bytes + static_cast<size_t>(m) * kc + ((m * kc_blocks + 15) / 16) * 16
        + ((static_cast<size_t>(rows) * kc_blocks + 15) / 16) * 16
        + static_cast<size_t>(ck - 1) * rows * m * sizeof(float) + (aliased ? 0 : red_bytes);
}

template <int WARPS, int CLUSTER_K, int RT>
void launchWoA(WoaParams const& p, bool pdl, cudaStream_t stream)
{
    auto kernel = csa2_lowm_wo_a_kernel<WARPS, CLUSTER_K, RT>;
    static bool const configured = [&]()
    {
        int device = 0, max_optin = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        cudaFuncAttributes attrs = {};
        if (cudaFuncGetAttributes(&attrs, kernel) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        bool ok = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                      max_optin - static_cast<int>(attrs.sharedSizeBytes))
            == cudaSuccess;
        ok = ok
            && cudaFuncSetAttribute(
                   kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)
                == cudaSuccess;
        if (!ok)
        {
            cudaGetLastError();
        }
        return ok;
    }();
    TLLM_CHECK_WITH_INFO(configured, "csa2_lowm_wo_a: failed to configure the kernel");
    size_t const smem = woaSmemBytes(WARPS, CLUSTER_K, RT, p.M, p.GW);
    cudaFuncAttributes fattrs = {};
    cudaFuncGetAttributes(&fattrs, kernel);
    TLLM_CHECK_WITH_INFO(static_cast<int>(smem) <= fattrs.maxDynamicSharedSizeBytes,
        "csa2_lowm_wo_a: shared memory request %d exceeds the limit %d", static_cast<int>(smem),
        fattrs.maxDynamicSharedSizeBytes);
    int const kc = p.GW / CLUSTER_K;
    size_t const w_bytes = static_cast<size_t>(16 * RT) * (kc + kWoRowPad);
    int const red_aliased = static_cast<size_t>(WARPS) * 16 * RT * 8 * sizeof(float) <= w_bytes ? 1 : 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.G * p.R / (16 * RT) * CLUSTER_K);
    cfg.blockDim = dim3(WARPS * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = CLUSTER_K;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p, red_aliased);
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TLLM_CUDA_CHECK(err);
    }
}

} // namespace

// (warps, cluster_k, row_tiles): the configurations the op's table picks (1..2 rows, 3..8 rows).
#define CSA2_LOW_M_WO_CONFIGS(X) X(4, 2, 2) X(8, 4, 2)

bool isCsa2LowMWoASupported(int32_t warps, int32_t clusterK, int32_t rowTiles, int32_t m, int32_t groups,
    int32_t rank, int32_t groupWidth, int32_t headDim, int32_t nopeDim)
{
    bool built = false;
#define CSA2_WO_IS_BUILT(W, C, R) built = built || (warps == W && clusterK == C && rowTiles == R);
    CSA2_LOW_M_WO_CONFIGS(CSA2_WO_IS_BUILT)
#undef CSA2_WO_IS_BUILT
    if (!built || m < 1 || m > 8 || groups < 1 || rank % (16 * rowTiles) != 0)
    {
        return false;
    }
    if (groupWidth % (clusterK * 128) != 0 || (groupWidth / clusterK / 32) % warps != 0)
    {
        return false;
    }
    int const rope = headDim - nopeDim;
    if (headDim <= 0 || headDim % 32 != 0 || nopeDim % 32 != 0 || rope <= 0 || rope % 32 != 0
        || groupWidth % headDim != 0)
    {
        return false;
    }
    return csa2LowMWoASmemBytes(warps, clusterK, rowTiles, m, groupWidth) + 64 <= 101376;
}

size_t csa2LowMWoASmemBytes(int32_t warps, int32_t clusterK, int32_t rowTiles, int32_t m, int32_t groupWidth)
{
    return woaSmemBytes(warps, clusterK, rowTiles, m, groupWidth);
}

void invokeCsa2LowMWoA(__nv_bfloat16 const* o, int32_t ldo, void const* positions, bool positions64,
    float const* cosSin, int32_t csStride, uint8_t const* w, uint8_t const* wsc, __nv_bfloat16* out, int32_t ldOut,
    int32_t m, int32_t groups, int32_t rank, int32_t groupWidth, int32_t headDim, int32_t nopeDim, int32_t warps,
    int32_t clusterK, int32_t rowTiles, bool pdl, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(
        isCsa2LowMWoASupported(warps, clusterK, rowTiles, m, groups, rank, groupWidth, headDim, nopeDim),
        "csa2_lowm_wo_a: unsupported configuration (warps %d, cluster_k %d, row_tiles %d) at M=%d", warps, clusterK,
        rowTiles, m);
    WoaParams p{};
    p.o = o;
    p.ldo = ldo;
    p.pos = positions;
    p.pos64 = positions64 ? 1 : 0;
    p.cs = cosSin;
    p.cs_stride = csStride;
    p.w = w;
    p.wsc = wsc;
    p.out = out;
    p.ld_out = ldOut;
    p.M = m;
    p.G = groups;
    p.R = rank;
    p.GW = groupWidth;
    p.head_dim = headDim;
    p.nope = nopeDim;
    p.half_rope = (headDim - nopeDim) / 2;
#define CSA2_WO_DISPATCH(W, C, R)                                                                                      \
    if (warps == W && clusterK == C && rowTiles == R)                                                                  \
    {                                                                                                                  \
        launchWoA<W, C, R>(p, pdl, stream);                                                                            \
        return;                                                                                                        \
    }
    CSA2_LOW_M_WO_CONFIGS(CSA2_WO_DISPATCH)
#undef CSA2_WO_DISPATCH
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
