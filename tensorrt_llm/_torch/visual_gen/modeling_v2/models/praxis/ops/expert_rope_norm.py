"""The action expert's rotary + RMS norm of q and k: op `praxis.expert_qk_rope_norm`.

q [1, NQ, H * D] and k [1, NK, H * D] (projection outputs; k may be a strided view of to_kv's output),
their rotary tables [1, N, D / 2, 2] float32 -> (q, k) as [1, H, N, D], rotated then normalized.

  reference  the PR's ActionExpertBlock code: rms_norm(apply_rope(split(x), table)) for q and for k
             (main served this as eager apply_rope + praxis.expert_rms_norm "triton", bitwise equal)
  triton     one fused launch for q's and k's heads (kernels/expert_rope_norm.py),
             bitwise equal to the reference on CUDA
"""
from __future__ import annotations

from torch import Tensor

from ..runtime import ops

from .norms import rms_norm  # the PR's expert rms_norm (reference of praxis.expert_rms_norm)
from .rope import apply_rope


@ops.op("praxis.expert_qk_rope_norm")
def expert_qk_rope_norm_ref(q: Tensor, k: Tensor, q_table: Tensor, k_table: Tensor, num_heads: int,
                            head_dim: int, eps: float = 1e-4) -> tuple[Tensor, Tensor]:
    def split(t: Tensor) -> Tensor:
        return t.view(t.shape[0], t.shape[1], num_heads, head_dim).transpose(1, 2)

    return (rms_norm(apply_rope(split(q), q_table), eps),
            rms_norm(apply_rope(split(k), k_table), eps))


@ops.implement("praxis.expert_qk_rope_norm", "triton")
def expert_qk_rope_norm_triton(q: Tensor, k: Tensor, q_table: Tensor, k_table: Tensor, num_heads: int,
                               head_dim: int, eps: float = 1e-4) -> tuple[Tensor, Tensor]:
    from ..kernels import expert_rope_norm as kern
    if not kern.supported(q, k, q_table, k_table, num_heads, head_dim):
        return expert_qk_rope_norm_ref(q, k, q_table, k_table, num_heads, head_dim, eps)
    return kern.expert_qk_rope_norm(q, k, q_table, k_table, num_heads, head_dim, eps)
