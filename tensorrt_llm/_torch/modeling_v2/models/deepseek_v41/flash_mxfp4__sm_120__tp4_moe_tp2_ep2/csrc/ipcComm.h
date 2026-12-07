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

//! Decode-size TP collectives over CUDA IPC slabs on PCIe P2P, one kernel per call, graph-capturable
//! (ported from the cz-inference-engine DeepSeek-V4.1 recipe, kernels/ipc_bf16.cu). Each rank owns one slab:
//! [flags | parity-0 region | parity-1 region]; peers push into it (PCIe posted writes, never remote reads). Flags
//! and per-block epochs follow ipcProto.cuh. The grid is fixed (every launch, every mode), so every block's epoch
//! agrees on every rank as long as every rank issues the same sequence of calls on the workspace.
namespace kernels::ipc_comm
{

constexpr int kMaxRanks = 8;
//! BF16 wire: grid (W - 1) x chunks, chunks <= kBf16MaxChunks; flags [2 rounds][kMaxRanks src][kBf16MaxBlocks].
constexpr int kBf16MaxChunks = 64;
constexpr int kBf16MaxBlocks = (kMaxRanks - 1) * kBf16MaxChunks;
constexpr int64_t kBf16FlagsBytes = int64_t{2} * kMaxRanks * kBf16MaxBlocks * sizeof(uint32_t);
//! Bytes of a cudaIpcMemHandle_t.
constexpr int kIpcHandleBytes = static_cast<int>(sizeof(cudaIpcMemHandle_t));

//! BF16-wire workspace (sum_bf16 and all_gather_bytes share its flags and epochs). slabs[q] = rank q's slab as
//! mapped in this process.
struct Bf16Workspace
{
    char* slabs[kMaxRanks] = {};
    uint32_t* cnt = nullptr; //!< this rank's per-block epochs [kBf16MaxBlocks] (device)
    int32_t rank = 0;
    int32_t world = 0;
    int64_t region16 = 0; //!< 16-byte units per parity region
    int32_t chunks = 16;
    int32_t threads = 128;
    uint64_t timeoutNs = 30ull * 1000000000ull;
};

// ---- slabs (host) ---------------------------------------------------------------------------------------------
//! cudaMalloc + cudaMemset 0 + device synchronize.
void* slabAlloc(int64_t bytes);
void slabFree(void* ptr);
//! cudaIpcGetMemHandle of a slabAlloc pointer into `out` (kIpcHandleBytes bytes).
void slabIpcHandle(void* ptr, uint8_t* out);
//! cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess) of a peer's handle.
void* slabIpcOpen(uint8_t const* handle);
void slabIpcClose(void* ptr);
//! A zeroed device counter array of n uint32 (per-block epochs).
uint32_t* counterAlloc(int64_t n);
void counterFree(uint32_t* p);

// ---- BF16 wire ------------------------------------------------------------------------------------------------
//! Largest numel served by {one-shot, two-shot}.
void bf16Capacity(Bf16Workspace const& ws, int64_t out[2]);
//! out = bf16_rn(((p0 + p1) + p2) + p3) with p_q = float(bf16_rn(x_q)) (x FP32: RNE in the copy-in; x BF16: as is),
//! FP32 __fadd_rn in rank order, one RNE. out BF16, never aliasing x. numel % (8 W) == 0. mode: 0 one-shot,
//! 1 two-shot (one destination per CTA).
void invokeSumBf16(Bf16Workspace const& ws, void const* x, bool xIsFloat, __nv_bfloat16* out, int64_t numel,
    int32_t mode, bool pdl, bool triggerEarly, cudaStream_t stream);
//! out = [x_0 | x_1 | ... | x_{W-1}] (rank order, a byte copy). bytesPerRank % 16 == 0, x / out 16-byte aligned,
//! W * bytesPerRank <= one parity region.
void invokeAllGatherBytes(Bf16Workspace const& ws, void const* x, void* out, int64_t bytesPerRank, bool pdl,
    bool triggerEarly, cudaStream_t stream);
//! Test hook (collective: every rank, same value, all streams idle): this rank's epochs and own flags := value.
void bf16SeedEpoch(Bf16Workspace const& ws, uint32_t value);

//! Load every kernel instantiation for world size `world` (cudaFuncGetAttributes), so lazy module loading never
//! happens inside a stream capture. Not collective.
void preloadBf16Kernels(int32_t world);

} // namespace kernels::ipc_comm

TRTLLM_MV2_NAMESPACE_END
