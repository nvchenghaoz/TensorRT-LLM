# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch of the weights a decode step reads next, issued on a side stream beside the in-graph
all-reduces (``l2_prefetch.py``: the kernels; ``sites.py``: the prefetch stream and site policy)."""
