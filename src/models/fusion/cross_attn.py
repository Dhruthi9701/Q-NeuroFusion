"""Option A (Primary): Fleximodal Cross-Attention + Missingness-Aware Dual MoE Router."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


