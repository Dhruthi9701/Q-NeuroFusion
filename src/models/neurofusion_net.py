"""Unified Q-NeuroFusion v2 Architecture & Curriculum Trainer.

Integrates:
1. Disentangled Modality Tokenizers + Missing Modality Bank (`encoders.py`)
2. Pluggable Cross-Modal Fusion (`cross_attn` | `mps` | `vqc`)
3. Continuous-Time Delta-t Attention + Dilated Causal TCN (`mtand_tcn.py`)
4. Optional Unsupervised CORAL Domain Adaptation (`domain_adapt.py`)
5. Post-hoc Temperature Calibration + Modality Value-of-Information (VoI) Sensitivity
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.collate import TrajectoryDataset, collate_trajectories
from src.data.schema import MODALITY_ORDER, PatientTrajectory
from src.models.encoders import DisentangledFleximodalTokenizer
from src.models.fusion import (
    FleximodalCrossAttentionMoE,
    LocalObservableVQCFusion,
    MPSTensorFusion,
)
from src.models.temporal.domain_adapt import coral_alignment_loss
from src.models.temporal.mtand_tcn import ContinuousTimeMTANDTCN


class QNeuroFusionNet(nn.Module):
    """End-to-end fleximodal continuous-time longitudinal risk network."""

    def __init__(
        self,
        shared_dim: int = 24,
        specific_dim: int = 24,
        token_dim: int = 32,
        num_heads: int = 4,
        dilations: Sequence[int] = (1, 2, 4),
        fusion_type: str = "cross_attn",
        mps_bond_dim: int = 8,
        vqc_qubits: int = 8,
        vqc_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type
        self.tokenizer = DisentangledFleximodalTokenizer(
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            token_dim=token_dim,
            dropout=dropout,
        )

        num_m = len(MODALITY_ORDER)
        if fusion_type == "cross_attn":
            self.fusion = FleximodalCrossAttentionMoE(
                token_dim=token_dim,
                num_modalities=num_m,
                num_heads=num_heads,
                dropout=dropout,
            )
        elif fusion_type == "mps":
            self.fusion = MPSTensorFusion(
                token_dim=token_dim,
                num_modalities=num_m,
                phys_dim=8,
                bond_dim=mps_bond_dim,
            )
        elif fusion_type == "vqc":
            self.fusion = LocalObservableVQCFusion(
                token_dim=token_dim,
                num_modalities=num_m,
                n_qubits=vqc_qubits,
                n_layers=vqc_layers,
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

        self.temporal = ContinuousTimeMTANDTCN(
            d_model=token_dim,
            num_heads=num_heads,
            dilations=dilations,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, 1),
        )

    def forward(self, batch: Dict[str, object], device: torch.device) -> Dict[str, torch.Tensor]:
        feats = {m: batch["features"][m].to(device) for m in MODALITY_ORDER}
        f_masks = {m: batch["feature_masks"][m].to(device) for m in MODALITY_ORDER}
        m_masks = {m: batch["modality_masks"][m].to(device) for m in MODALITY_ORDER}
        times = batch["times"].to(device)
        deltas = batch["deltas"].to(device)
        visit_mask = batch["visit_mask"].to(device)

        tokens, mod_mask_stack, align_loss = self.tokenizer(feats, f_masks, m_masks, visit_mask)
        visit_embeds, mod_weights = self.fusion(tokens, mod_mask_stack)
        traj_repr, seq_out, visit_weights = self.temporal(visit_embeds, times, deltas, visit_mask)
        logits = self.classifier(traj_repr).squeeze(-1)

        return {
            "logits": logits,
            "traj_repr": traj_repr,
            "seq_out": seq_out,
            "mod_weights": mod_weights,
            "visit_weights": visit_weights,
            "align_loss": align_loss,
        }


class QNeuroFusionTrainer:
    """Curriculum missing-modality trainer with temperature scaling & VoI explainability."""

    def __init__(
        self,
        fusion_type: str = "cross_attn",
        shared_dim: int = 24,
        specific_dim: int = 24,
        token_dim: int = 32,
        mps_bond_dim: int = 8,
        vqc_qubits: int = 8,
        vqc_layers: int = 2,
        epochs: int = 42,
        batch_size: int = 32,
        lr: float = 1.5e-3,
        jsd_weight: float = 0.10,
        coral_weight: float = 0.08,
        curriculum_max_drop: float = 0.50,
        seed: int = 42,
    ) -> None:
        self.fusion_type = fusion_type
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        self.token_dim = token_dim
        self.mps_bond_dim = mps_bond_dim
        self.vqc_qubits = vqc_qubits
        self.vqc_layers = vqc_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.jsd_weight = jsd_weight
        self.coral_weight = coral_weight
        self.curriculum_max_drop = curriculum_max_drop
        self.seed = seed

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[QNeuroFusionNet] = None
        self.temperature: float = 1.0

    def _build_model(self) -> QNeuroFusionNet:
        return QNeuroFusionNet(
            shared_dim=self.shared_dim,
            specific_dim=self.specific_dim,
            token_dim=self.token_dim,
            fusion_type=self.fusion_type,
            mps_bond_dim=self.mps_bond_dim,
            vqc_qubits=self.vqc_qubits,
            vqc_layers=self.vqc_layers,
        ).to(self.device)
