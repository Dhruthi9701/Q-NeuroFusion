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


class DisentangledFleximodalTokenizer(nn.Module):
    """Tokenize 5 asynchronous modalities per visit with disentanglement & missingness bank."""

    def __init__(
        self,
        shared_dim: int = 24,
        specific_dim: int = 24,
        token_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        self.token_dim = token_dim
        self.num_modalities = len(MODALITY_ORDER)

        self.shared_encoders = nn.ModuleDict()
        self.specific_encoders = nn.ModuleDict()
        self.token_projectors = nn.ModuleDict()
        self.bank_gates = nn.ModuleDict()

        for m in MODALITY_ORDER:
            d_in = MODALITY_DIMS[m] * 3  # [value, baseline_delta, feature_mask]
            self.shared_encoders[m] = nn.Sequential(
                nn.Linear(d_in, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, shared_dim),
            )
            self.specific_encoders[m] = nn.Sequential(
                nn.Linear(d_in, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, specific_dim),
            )
            self.token_projectors[m] = nn.Sequential(
                nn.Linear(shared_dim + specific_dim, token_dim),
                nn.LayerNorm(token_dim),
            )
            self.bank_gates[m] = nn.Sequential(
                nn.Linear(shared_dim, token_dim),
                nn.Tanh(),
            )

        # Learnable Missing Modality Bank anchor prototypes (one per modality)
        self.missing_bank = nn.Parameter(0.02 * torch.randn(self.num_modalities, token_dim))
        self.modality_id_emb = nn.Parameter(0.02 * torch.randn(self.num_modalities, token_dim))
