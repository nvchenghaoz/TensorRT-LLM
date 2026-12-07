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

#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Whether `invokeCsa2LowMWoA` is built for (warps, clusterK, rowTiles) at M rows and supports the shape.
bool isCsa2LowMWoASupported(int32_t warps, int32_t clusterK, int32_t rowTiles, int32_t m, int32_t groups,
    int32_t rank, int32_t groupWidth, int32_t headDim, int32_t nopeDim);

//! Dynamic shared memory one CTA of `invokeCsa2LowMWoA` requests.
size_t csa2LowMWoASmemBytes(int32_t warps, int32_t clusterK, int32_t rowTiles, int32_t m, int32_t groupWidth);

//! SM120 decode wo_a of the CSA2 (DeepSeek-V4.1-Flash) output projection in one launch:
//!   out[m, g * rank + r] = sum_k q(m, g, k) * w[g * rank + r, k], q = the MXFP8 quantization (one UE8M0 scale per 32
//! values, byte-equal to trtllm::mxfp8_quantize) of the BF16 inverse-RoPE'd attention output `o` [M, groups *
//! groupWidth] (heads of `headDim`, the last headDim - nopeDim of each interleaved rotary dims; cos/sin rows `cosSin`
//! [pos][cos(half) | sin(half)] FP32; the rotation byte-equal to mla_rope_inplace's inverse form). `w` is E4M3
//! [groups * rank, groupWidth] with per-row 1x32 UE8M0 scales `wsc` [groups * rank, groupWidth / 32] (row-major
//! bytes). Weights and scales are staged before griddepcontrol.wait; the kernel triggers its dependents at start.
void invokeCsa2LowMWoA(__nv_bfloat16 const* o, int32_t ldo, void const* positions, bool positions64,
    float const* cosSin, int32_t csStride, uint8_t const* w, uint8_t const* wsc, __nv_bfloat16* out, int32_t ldOut,
    int32_t m, int32_t groups, int32_t rank, int32_t groupWidth, int32_t headDim, int32_t nopeDim, int32_t warps,
    int32_t clusterK, int32_t rowTiles, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
