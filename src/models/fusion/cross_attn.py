"""Option A (Primary): Fleximodal Cross-Attention + Missingness-Aware Dual MoE Router."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class FleximodalCrossAttentionMoE(nn.Module):
    """Cross-modal attention across modality tokens followed by Generalized/Specialized MoE."""

    def __init__(
        self,
        token_dim: int = 32,
        num_modalities: int = 5,
        num_heads: int = 4,
        num_experts: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_modalities = num_modalities
        self.num_experts = num_experts

        self.obs_status_emb = nn.Embedding(2, token_dim)  # 0 = bank-imputed, 1 = observed
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(token_dim)

        # Modality salience scorer for explainable fusion pooling
        self.salience_net = nn.Sequential(
            nn.Linear(token_dim + 1, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

        # Flex-MoE style Generalized + Missingness-Specialized Expert Bank
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(token_dim, token_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(token_dim * 2, token_dim),
                )
                for _ in range(num_experts)
            ]
        )
        # Router takes pooled token + binary modality availability pattern M in {0,1}^M
        self.router = nn.Linear(token_dim + num_modalities, num_experts)
        self.norm2 = nn.LayerNorm(token_dim)
