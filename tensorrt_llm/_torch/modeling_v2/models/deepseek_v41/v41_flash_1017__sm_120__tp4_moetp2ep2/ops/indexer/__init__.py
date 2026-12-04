# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP-parallel CSA2 decode indexers: paged FP4 decode scores (``scores.py``, Triton), the row
split and its all-gather (``rowpar.py``), the key split with its exact top-k merge (``splitkey.py``)
and PyTorch references (``reference.py``). The ModelCore's ``csa2_indexer.py`` wires them into the
CSA2 indexer."""
