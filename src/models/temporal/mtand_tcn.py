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


class CausalConvBlock(nn.Module):
    """Strictly causal 1D dilated convolution block (zero future leakage)."""

    def __init__(self, channels: int, kernel_size: int = 2, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> transpose to (B, C, T)
        xt = x.transpose(1, 2)
        xt_padded = F.pad(xt, (self.left_pad, 0))
        out = self.conv(xt_padded).transpose(1, 2)
        out = self.dropout(F.gelu(self.norm(out)))
        return x + out


class ContinuousTimeMTANDTCN(nn.Module):
    """Hybrid continuous-time attention + dilated causal TCN trajectory encoder."""

    def __init__(
        self,
        d_model: int = 32,
        num_heads: int = 4,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.delta_proj = nn.Linear(1, d_model)

        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d_model)

        self.tcn_blocks = nn.ModuleList(
            [CausalConvBlock(d_model, kernel_size=2, dilation=int(d), dropout=dropout) for d in dilations]
        )
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.out_norm = nn.LayerNorm(d_model)

        # Temporal visit importance pooling
        self.pool_score = nn.Linear(d_model + 1, 1)

    def forward(
        self,
        visit_embeds: torch.Tensor,
        times: torch.Tensor,
        deltas: torch.Tensor,
        visit_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process `(B, T, D)` visit sequence into trajectory representation `(B, D)`."""
        bsz, max_t, _ = visit_embeds.shape
        t_emb = self.time_enc(times)
        dt_emb = self.delta_proj(deltas.unsqueeze(-1))
        h_in = visit_embeds + t_emb + 0.5 * dt_emb

        # Causal mask ensures visit t only attends to visits <= t (supports online longitudinal triage!)
        causal_mask = torch.triu(
            torch.ones((max_t, max_t), device=visit_embeds.device, dtype=torch.bool),
            diagonal=1,
        )
        key_pad_mask = visit_mask < 0.5

        attn_out, _ = self.mha(
            h_in,
            h_in,
            h_in,
            attn_mask=causal_mask,
            key_padding_mask=key_pad_mask,
            need_weights=False,
        )
        h_attn = self.attn_norm(h_in + attn_out)

        h_tcn = h_in * visit_mask.unsqueeze(-1)
        for blk in self.tcn_blocks:
            h_tcn = blk(h_tcn) * visit_mask.unsqueeze(-1)

        g = self.gate(torch.cat([h_attn, h_tcn], dim=-1))
        seq_out = self.out_norm(g * h_attn + (1.0 - g) * h_tcn) * visit_mask.unsqueeze(-1)

        # Recency + content weighted pooling across valid visits
        pool_logits = self.pool_score(torch.cat([seq_out, times.unsqueeze(-1)], dim=-1)).squeeze(-1)
        pool_logits = pool_logits.masked_fill(visit_mask < 0.5, -1e9)
        visit_weights = F.softmax(pool_logits, dim=-1)  # (B, T)

        traj_repr = torch.sum(seq_out * visit_weights.unsqueeze(-1), dim=1)  # (B, D)
        return traj_repr, seq_out, visit_weights
