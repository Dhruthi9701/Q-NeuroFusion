"""Continuous-Time Multi-Time Attention (mTAND) + Multi-Scale Dilated Causal TCN.

Models irregular longitudinal trajectories `(B, T, D)` with exact continuous visit
timestamps `t` and inter-visit gaps `delta_t` without uniform grid interpolation:
1. Continuous-Time Multi-Head Self-Attention (`mTAND` / `ContiFormer` inspired) embeds
   continuous timestamps `t` via linear + periodic Fourier features.
2. Dilated Causal TCN (`dilations = [1, 2, 4]`) with strict left-only causal padding
   captures local velocity and multi-visit decline trends conditioned on `delta_t`.
"""

from __future__ import annotations

from typing import Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousTimeEncoding(nn.Module):
    """Learnable linear + sinusoidal continuous timestamp embedding phi(t)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear_time = nn.Linear(1, 1)
        self.periodic_time = nn.Linear(1, d_model - 1)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        t = times.unsqueeze(-1)  # (B, T, 1)
        lin = self.linear_time(t)
        per = torch.sin(self.periodic_time(t))
        return torch.cat([lin, per], dim=-1)  # (B, T, d_model)
