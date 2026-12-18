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

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/csa2LowMWo.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

//! SM120 CSA2 decode wo_a: BF16 inverse RoPE + MXFP8 quantization + grouped low-M E4M3 GEMM in one launch.
//!
//! @param o BF16 [M, groups * groupWidth] attention output (unit column stride, 16-byte aligned rows). Not modified.
//! @param positions int32 or int64 [M] token positions, each a row of cosSin (not checked here: no host sync).
//! @param cosSin FP32 [P, rope] rotary table, row `pos` = cos[(headDim - nope) / 2] then sin[(headDim - nope) / 2].
//! @param w E4M3 [groups * rank, groupWidth] contiguous.
//! @param wsc UE8M0 bytes (uint8) [groups * rank, groupWidth / 32] per-row 1x32 scale exponents, contiguous.
//! Every tensor is on o's device.
//! @return BF16 [M, groups * rank], out[m, g * rank + r].
torch::Tensor csa2LowMWoA(torch::Tensor const& o, torch::Tensor const& positions, torch::Tensor const& cosSin,
    torch::Tensor const& w, torch::Tensor const& wsc, int64_t groups, int64_t headDim, int64_t nopeDim, int64_t warps,
    int64_t clusterK, int64_t rowTiles)
{
    TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.dim() == 2 && o.stride(1) == 1,
        "o must be a 2-D bf16 CUDA tensor with unit column stride");
    c10::cuda::CUDAGuard const deviceGuard{o.device()};
    int const sm = tensorrt_llm::common::getSMVersion(); // o's GPU (the guard)
    TORCH_CHECK(sm == 120, "csa2_lowm_wo_a requires SM120, got SM", sm);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(o.data_ptr()) % 16 == 0 && o.stride(0) % 8 == 0,
        "o rows must be 16-byte aligned");
    auto const onDevice = [&](torch::Tensor const& t) { return t.is_cuda() && t.device() == o.device(); };
    TORCH_CHECK(onDevice(positions) && onDevice(cosSin) && onDevice(w) && onDevice(wsc),
        "positions, cos_sin, w and wsc must be CUDA tensors on o's device");
    int64_t const m = o.size(0);
    TORCH_CHECK(groups >= 1 && o.size(1) > 0 && o.size(1) % groups == 0, "o width must be groups * groupWidth > 0");
    int64_t const gw = o.size(1) / groups;
    TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && w.is_contiguous() && w.dim() == 2 && w.size(1) == gw
            && w.size(0) > 0 && w.size(0) % groups == 0,
        "w must be a contiguous e4m3 [groups * rank, groupWidth] tensor");
    int64_t const rank = w.size(0) / groups;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "w must be 16-byte aligned");
    TORCH_CHECK(wsc.scalar_type() == at::kByte && wsc.is_contiguous() && wsc.dim() == 2 && wsc.size(0) == w.size(0)
            && wsc.size(1) == gw / 32,
        "wsc must be contiguous uint8 UE8M0 bytes [groups * rank, groupWidth / 32]");
    TORCH_CHECK(positions.numel() == m && positions.is_contiguous()
            && (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
        "positions must be contiguous int32/int64 [M]");
    int64_t const half = (headDim - nopeDim) / 2;
    TORCH_CHECK(cosSin.scalar_type() == at::kFloat && cosSin.dim() == 2 && cosSin.size(0) > 0
            && cosSin.stride(1) == 1 && cosSin.size(1) == 2 * half && cosSin.stride(0) % 4 == 0
            && reinterpret_cast<uintptr_t>(cosSin.data_ptr()) % 16 == 0,
        "cos_sin must be a nonempty fp32 [P, 2 * half_rope] table with 16-byte aligned rows");
    TORCH_CHECK(TRTLLM_MV2_NS::kernels::isCsa2LowMWoASupported(static_cast<int32_t>(warps),
                    static_cast<int32_t>(clusterK), static_cast<int32_t>(rowTiles), static_cast<int32_t>(m),
                    static_cast<int32_t>(groups), static_cast<int32_t>(rank), static_cast<int32_t>(gw),
                    static_cast<int32_t>(headDim), static_cast<int32_t>(nopeDim)),
        "csa2_lowm_wo_a: unsupported configuration (warps ", warps, ", cluster_k ", clusterK, ", row_tiles ", rowTiles,
        ") at M=", m);
    auto out = torch::empty({m, groups * rank}, o.options());
    TRTLLM_MV2_NS::kernels::invokeCsa2LowMWoA(reinterpret_cast<__nv_bfloat16 const*>(o.data_ptr()),
        static_cast<int32_t>(o.stride(0)), positions.data_ptr(), positions.scalar_type() == at::kLong,
        cosSin.data_ptr<float>(), static_cast<int32_t>(cosSin.stride(0)),
        reinterpret_cast<uint8_t const*>(w.data_ptr()), reinterpret_cast<uint8_t const*>(wsc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int32_t>(out.stride(0)),
        static_cast<int32_t>(m), static_cast<int32_t>(groups), static_cast<int32_t>(rank), static_cast<int32_t>(gw),
        static_cast<int32_t>(headDim), static_cast<int32_t>(nopeDim), static_cast<int32_t>(warps),
        static_cast<int32_t>(clusterK), static_cast<int32_t>(rowTiles), tensorrt_llm::common::getEnvEnablePDL(),
        at::cuda::getCurrentCUDAStream(o.get_device()));
    return out;
}

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "csa2_lowm_wo_a(Tensor o, Tensor positions, Tensor cos_sin, Tensor w, Tensor wsc, int groups, int head_dim, "
        "int nope_dim, int warps, int cluster_k, int row_tiles) -> Tensor");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("csa2_lowm_wo_a", &TRTLLM_MV2_NS::torch_ext::csa2LowMWoA);
}
