"""Option B (Quantum-Inspired): Matrix Product State (MPS / Tensor Train) Multimodal Fusion.

Contracts an open-boundary 1D tensor network chain across the M=5 modality local spaces
augmented with homogeneous coordinate `1` (capturing unimodal, bimodal, ..., 5-modal
multiplicative interactions with O(M * d_p * chi^2) parameter efficiency).
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MPSTensorFusion(nn.Module):
    """Low-rank Matrix Product State (MPS) tensor contraction across modalities."""

    def __init__(
        self,
        token_dim: int = 32,
        num_modalities: int = 5,
        phys_dim: int = 8,
        bond_dim: int = 8,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.num_modalities = num_modalities
        self.phys_dim = phys_dim  # +1 homogeneous coordinate -> d_local = phys_dim + 1
        self.bond_dim = bond_dim
        d_loc = phys_dim + 1

        self.local_proj = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(token_dim, phys_dim), nn.Tanh())
                for _ in range(num_modalities)
            ]
        )

        # Initialize MPS cores near identity-preserving regime to prevent contraction blowup/vanishing
        self.left_core = nn.Parameter(torch.randn(d_loc, bond_dim) * 0.15)
        self.mid_cores = nn.ParameterList(
            [
                nn.Parameter(
                    torch.eye(bond_dim).unsqueeze(1).repeat(1, d_loc, 1) * (1.0 / d_loc)
                    + 0.08 * torch.randn(bond_dim, d_loc, bond_dim)
                )
                for _ in range(num_modalities - 2)
            ]
        )
        self.right_core = nn.Parameter(torch.randn(bond_dim, d_loc, token_dim) * 0.12)

        self.res_proj = nn.Linear(token_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Contract MPS across `M` modalities into `(B, T, D)` + `(B, T, M)` salience weights."""
        bsz, max_t, num_m, dim = tokens.shape
        flat_tok = tokens.reshape(bsz * max_t, num_m, dim)
        flat_mask = mod_mask.reshape(bsz * max_t, num_m)
        n_bt = bsz * max_t

        local_vecs = []
        norms = []
        ones = torch.ones((n_bt, 1), device=tokens.device, dtype=tokens.dtype)
        for m_idx in range(num_m):
            v = self.local_proj[m_idx](flat_tok[:, m_idx, :])  # (N, phys_dim)
            norms.append(v.norm(dim=-1) + 0.25 * flat_mask[:, m_idx])
            local_vecs.append(torch.cat([ones, v], dim=-1))  # (N, d_loc)

        # Left boundary contraction: (N, d_loc) x (d_loc, chi) -> (N, chi)
        state = torch.matmul(local_vecs[0], self.left_core)

        # Middle sites sweep: (N, chi) x (chi, d_loc, chi) x (N, d_loc) -> (N, chi)
        for m_idx, core in enumerate(self.mid_cores, start=1):
            state = torch.einsum("ni,ijk,nj->nk", state, core, local_vecs[m_idx])
            state = F.layer_norm(state, (self.bond_dim,))

        # Right boundary contraction -> output embedding (N, token_dim)
        mps_out = torch.einsum("ni,ijd,nj->nd", state, self.right_core, local_vecs[-1])

        # Additive residual from observed-weighted mean prevents underfitting on linear signals
        denom = flat_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_tok = (flat_tok * flat_mask.unsqueeze(-1)).sum(dim=1) / denom
        fused = self.norm(mps_out + self.res_proj(mean_tok))

        salience = F.softmax(torch.stack(norms, dim=-1), dim=-1)
        return fused.reshape(bsz, max_t, dim), salience.reshape(bsz, max_t, num_m)
