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

    def forward(
        self,
        tokens: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse `(B, T, M, D)` tokens into `(B, T, D)` visit embeddings + `(B, T, M)` weights."""
        bsz, max_t, num_m, dim = tokens.shape
        flat_tok = tokens.reshape(bsz * max_t, num_m, dim)
        flat_mask = mod_mask.reshape(bsz * max_t, num_m)

        status_ids = (flat_mask > 0.5).long()
        h = flat_tok + self.obs_status_emb(status_ids)

        attn_out, _ = self.cross_attn(h, h, h, need_weights=False)
        h = self.norm1(h + attn_out)

        # Salience-weighted modality pooling (favoring observed streams while retaining bank context)
        sal_in = torch.cat([h, flat_mask.unsqueeze(-1)], dim=-1)
        sal_logits = self.salience_net(sal_in).squeeze(-1) + 0.5 * flat_mask
        mod_weights = F.softmax(sal_logits, dim=-1)  # (B*T, M)
        pooled = torch.sum(h * mod_weights.unsqueeze(-1), dim=1)  # (B*T, D)

        # Missingness-conditioned MoE routing (Top-2 sparse gating)
        router_logits = self.router(torch.cat([pooled, flat_mask], dim=-1))  # (B*T, E)
        top2_vals, top2_idx = torch.topk(router_logits, k=min(2, self.num_experts), dim=-1)
        top2_gates = F.softmax(top2_vals, dim=-1)  # (B*T, 2)

        expert_stack = torch.stack([exp(pooled) for exp in self.experts], dim=1)  # (B*T, E, D)
        chosen = torch.gather(
            expert_stack,
            dim=1,
            index=top2_idx.unsqueeze(-1).expand(-1, -1, dim),
        )
        moe_out = torch.sum(chosen * top2_gates.unsqueeze(-1), dim=1)
        fused = self.norm2(pooled + moe_out)

        return fused.reshape(bsz, max_t, dim), mod_weights.reshape(bsz, max_t, num_m)
