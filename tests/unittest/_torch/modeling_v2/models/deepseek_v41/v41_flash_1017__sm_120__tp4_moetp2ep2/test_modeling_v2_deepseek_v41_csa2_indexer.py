# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 ModelCore's candidate-consumer scores, on CPU."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.v41_flash_1017__sm_120__tp4_moetp2ep2.csa2_indexer import (  # noqa: E501
    candidate_logits,
)

pytestmark = pytest.mark.cpu_only


def test_candidate_logits_reads_candidate_columns_in_candidate_order():
    inf = torch.inf
    # Dense scores of two rows; column j is logical position j, invalid keys are -inf.
    logits = torch.tensor(
        [
            [0.0, 1.0, 2.0, -inf, 4.0, 5.0],
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        ]
    )
    row_lengths = torch.tensor([6, 3], dtype=torch.int32)
    candidates = torch.tensor([[5, 1, 3, -1], [2, 0, 4, 1]], dtype=torch.int32)
    expected = torch.tensor(
        [
            [5.0, 1.0, -inf, -inf],  # an invalid key and a -1 tail score -inf
            [12.0, 10.0, -inf, 11.0],  # position 4 is past the row's visible length
        ]
    )
    scores = candidate_logits(logits, candidates, row_lengths)
    assert scores.dtype == torch.float32 and scores.is_contiguous()
    torch.testing.assert_close(scores, expected)
