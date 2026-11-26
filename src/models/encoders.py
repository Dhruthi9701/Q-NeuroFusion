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

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        feature_masks: Dict[str, torch.Tensor],
        modality_masks: Dict[str, torch.Tensor],
        visit_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode visit-level multimodal inputs into `(tokens, mod_mask_stack, align_loss)`.

        Returns:
            tokens: (B, T, M, token_dim)
            mod_mask_stack: (B, T, M) in {0, 1}
            align_loss: scalar JSD + orthogonality regularization across active visits
        """
        shared_dict: Dict[str, torch.Tensor] = {}
        spec_dict: Dict[str, torch.Tensor] = {}

        for m in MODALITY_ORDER:
            x = features[m]  # (B, T, D_m)
            fmask = feature_masks[m]  # (B, T, D_m)
            # Longitudinal change from baseline visit t=0 (masked where baseline or current missing)
            x0 = x[:, 0:1, :]
            m0 = fmask[:, 0:1, :]
            delta_x = (x - x0) * (fmask * m0)
            enc_in = torch.cat([x, delta_x, fmask], dim=-1)

            shared_dict[m] = self.shared_encoders[m](enc_in)  # (B, T, shared_dim)
            spec_dict[m] = self.specific_encoders[m](enc_in)  # (B, T, specific_dim)

        shared_stack = torch.stack([shared_dict[m] for m in MODALITY_ORDER], dim=2)  # (B, T, M, d_s)
        mod_mask_stack = torch.stack([modality_masks[m] for m in MODALITY_ORDER], dim=2)  # (B, T, M)

        # Mean observed shared context at each visit (B, T, d_s)
        obs_count = mod_mask_stack.sum(dim=2, keepdim=True).clamp(min=1.0)
        mean_shared = (shared_stack * mod_mask_stack.unsqueeze(-1)).sum(dim=2) / obs_count

        # Compute Jensen-Shannon Divergence (JSD) across observed modalities in probability space
        log_probs = F.log_softmax(shared_stack, dim=-1)
        probs = torch.exp(log_probs)
        mixture_probs = (probs * mod_mask_stack.unsqueeze(-1)).sum(dim=2, keepdim=True) / obs_count.unsqueeze(-1)
        mixture_log = torch.log(mixture_probs.clamp(min=1e-7))

        kl_per_mod = F.kl_div(mixture_log.expand_as(probs), probs, reduction="none").sum(dim=-1)  # (B, T, M)
        active_multi = (mod_mask_stack.sum(dim=2) >= 2.0).float() * visit_mask  # (B, T)
        jsd_visit = (kl_per_mod * mod_mask_stack).sum(dim=2) / mod_mask_stack.sum(dim=2).clamp(min=1.0)
        jsd_loss = (jsd_visit * active_multi).sum() / active_multi.sum().clamp(min=1.0)

        # Subspace orthogonality penalty between shared and specific vectors (when dims match)
        ortho_loss = torch.tensor(0.0, device=visit_mask.device)
        if self.shared_dim == self.specific_dim:
            spec_stack = torch.stack([spec_dict[m] for m in MODALITY_ORDER], dim=2)
            cos_sim = F.cosine_similarity(shared_stack, spec_stack, dim=-1).abs()  # (B, T, M)
            active_m = mod_mask_stack * visit_mask.unsqueeze(-1)
            ortho_loss = (cos_sim * active_m).sum() / active_m.sum().clamp(min=1.0)

        # Assemble final tokens using Missing Modality Bank when M_{b,t,m} == 0
        token_list = []
        for idx, m in enumerate(MODALITY_ORDER):
            obs_tok = self.token_projectors[m](torch.cat([shared_dict[m], spec_dict[m]], dim=-1))
            bank_tok = self.missing_bank[idx].view(1, 1, -1) + 0.5 * self.bank_gates[m](mean_shared)
            m_flag = mod_mask_stack[:, :, idx : idx + 1]
            fused_tok = m_flag * obs_tok + (1.0 - m_flag) * bank_tok + self.modality_id_emb[idx].view(1, 1, -1)
            token_list.append(fused_tok)

        tokens = torch.stack(token_list, dim=2)  # (B, T, M, token_dim)
        return tokens, mod_mask_stack, jsd_loss + 0.1 * ortho_loss
