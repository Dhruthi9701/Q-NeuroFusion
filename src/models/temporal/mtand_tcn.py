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


