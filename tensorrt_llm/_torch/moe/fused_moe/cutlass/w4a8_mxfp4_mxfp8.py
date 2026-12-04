# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8``."""

import torch

from ..impl_contract import MoEDeployment, MoEEligibility, MoEProblem
from ..impl_identity import register_moe_impl
from ..quantization import W4A8MXFP4MXFP8CutlassFusedMoEMethod
from .base import CutlassFusedMoEBase, FusedMoeOpFlags, quantize_input_mxfp8
from .eligibility import HP_DTYPES, SmSupport, check_cutlass_leaf
from .identity import cutlass_descriptor

#: Calls of at least this many tokens hand their 16-bit activations straight to ``fused_moe``:
#: its row expansion (expandInputRowsKernel, need_mxfp8_quant) quantizes them to MXFP8 with the
#: same cvt_warp_fp16_to_mxfp8 the standalone ``mxfp8_quantize`` kernel uses, so one launch per
#: layer (and the FP8 copy's write and re-read) goes away, bitwise. Below it the measured gain is
#: within run-to-run noise (SM120, M=128), so small calls keep the standalone quantization.
MXFP8_FOLD_MIN_TOKENS = 1024


@register_moe_impl
class TrtllmCutlassW4a8Mxfp4Mxfp8Impl(CutlassFusedMoEBase):
    """``trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8``.

    Activations are MXFP8-quantized per forward: by ``mxfp8_quantize``, or, for large calls
    with no communication after the quantization, inside ``fused_moe``'s row expansion.
    """

    descriptor = cutlass_descriptor(
        "w4a8_mxfp4_mxfp8",
        "CUTLASS grouped GEMM over MXFP4 weights with dynamic MXFP8 activations.",
    )
    sm_support = SmSupport(allowed=frozenset({100, 103, 107, 120, 121}))
    supported_dtypes = HP_DTYPES
    supports_gptoss_style = True
    requires_oss_cutlass_build = True
    FUSED_MOE_OP_FLAGS = FusedMoeOpFlags(use_mxfp8_act_scaling=True)

    def quantize_input(self, x, post_quant_comm: bool = True, **kwargs):
        """MXFP8-quantize for CUTLASS, or hand a large 16-bit call through for ``fused_moe`` to
        quantize in its row expansion (bitwise the same rows). Calls followed by communication
        (``post_quant_comm``) always quantize here."""
        if not post_quant_comm and self._folds_quant_into_fused_moe(x):
            return x, None
        return quantize_input_mxfp8(self, x, post_quant_comm=post_quant_comm, **kwargs)

    def _folds_quant_into_fused_moe(self, x) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.dtype in (torch.bfloat16, torch.float16)
            # fused_moe reads 16-bit input as its output dtype.
            and x.dtype == (self.dtype or torch.bfloat16)
            and x.dim() == 2
            and x.shape[0] >= MXFP8_FOLD_MIN_TOKENS
            and x.shape[1] == self.hidden_size
            and x.shape[1] % self.quant_method.weight_alignment == 0
            and self.unpadded_hidden_size in (None, self.hidden_size)
            and x.is_contiguous()
        )

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        return check_cutlass_leaf(cls, p, d)

    def _get_quant_method(self) -> object:
        return W4A8MXFP4MXFP8CutlassFusedMoEMethod()
