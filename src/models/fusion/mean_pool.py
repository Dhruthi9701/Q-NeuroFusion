"""Ablation Baseline Fusion (`fusion_type='mean_pool'`): Additive Masked Mean Pooling.

Isolates the exact contribution of high-order cross-modal fusion (`Cross-Attn MoE`,
`MPS Tensor Network`, and `Local-VQC`) by replacing cross-modal interactions with a
simple masked linear average over modality tokens.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class AdditiveMeanPoolFusion(nn.Module):
    """Linear additive mean pooling without cross-modal attention, MPS, or VQC."""

    def __init__(self, token_dim: int = 32, num_modalities: int = 5) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_modalities = num_modalities
        self.proj = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = mod_mask / mod_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # If all masks are 0 (edge case), uniform average
        uniform = torch.full_like(mod_mask, 1.0 / float(self.num_modalities))
        weights = torch.where(mod_mask.sum(dim=-1, keepdim=True) > 0.0, weights, uniform)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=2)
        return self.proj(pooled), weights
