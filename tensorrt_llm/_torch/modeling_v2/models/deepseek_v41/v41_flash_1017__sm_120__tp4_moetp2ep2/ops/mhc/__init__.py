# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 mHC boundaries of this ModelCore (Triton, ported from cz-inference-engine).

``czie_boundary`` runs a boundary's post update, lagged collapse and RMSNorm in one main-stream
launch; ``czie_hc_mixes`` computes the next boundary's coefficients on the coefficient stream;
``czie_stream`` / ``mhc_final_collapse`` hold the shared pieces and the stream close.
"""
