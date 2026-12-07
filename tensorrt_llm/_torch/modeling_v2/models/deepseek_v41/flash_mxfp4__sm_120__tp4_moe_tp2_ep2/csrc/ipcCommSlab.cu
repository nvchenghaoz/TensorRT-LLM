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

// Host helpers of the CUDA-IPC collectives (ipcComm.h): the slabs every rank allocates and opens, and the per-block
// epoch counters. Setup only: called at load, never under a stream capture.

#include "deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/ipcComm.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cstring>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::ipc_comm
{

void* slabAlloc(int64_t bytes)
{
    TLLM_CHECK_WITH_INFO(bytes > 0, "ipc_comm: slab bytes %ld", static_cast<long>(bytes));
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&p, bytes));
    TLLM_CUDA_CHECK(cudaMemset(p, 0, bytes));
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    return p;
}

void slabFree(void* ptr)
{
    if (ptr != nullptr)
        TLLM_CUDA_CHECK(cudaFree(ptr));
}

void slabIpcHandle(void* ptr, uint8_t* out)
{
    cudaIpcMemHandle_t h;
    TLLM_CUDA_CHECK(cudaIpcGetMemHandle(&h, ptr));
    memcpy(out, &h, sizeof(h));
}

void* slabIpcOpen(uint8_t const* handle)
{
    cudaIpcMemHandle_t h;
    memcpy(&h, handle, sizeof(h));
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
    return p;
}

void slabIpcClose(void* ptr)
{
    if (ptr != nullptr)
        TLLM_CUDA_CHECK(cudaIpcCloseMemHandle(ptr));
}

uint32_t* counterAlloc(int64_t n)
{
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&p, n * sizeof(uint32_t)));
    TLLM_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(uint32_t)));
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    return static_cast<uint32_t*>(p);
}

void counterFree(uint32_t* p)
{
    if (p != nullptr)
        TLLM_CUDA_CHECK(cudaFree(p));
}

} // namespace kernels::ipc_comm

TRTLLM_MV2_NAMESPACE_END
