"""Disentangled Modality Tokenizers + Context-Conditioned Missing Modality Bank.

Synthesizes ideas from:
- DrFuse (Yao et al., AAAI 2024): Shared vs. modality-specific subspace disentanglement
  aligned across observed modalities via Jensen-Shannon Divergence (JSD).
- Flex-MoE (Yun et al., NeurIPS 2024): Learnable Missing Modality Bank prototypes
  conditioned on available shared context when an entire modality stream is absent.
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER


