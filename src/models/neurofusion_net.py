"""Unified Q-NeuroFusion v2 Architecture & Curriculum Trainer with Full Ablation Controls.

Exposes explicit structural flags for rigorous component-wise ablation studies:
- `use_missing_bank`: Toggle Missing Modality Bank + JSD subspace alignment vs zero-imputation
- `use_continuous_time`: Toggle continuous Fourier + delta_t encoding vs discrete index positions
- `use_causal_tcn`: Toggle parallel dilated causal TCN [1, 2, 4] branch vs attention-only
- `fusion_type`: Choose `cross_attn` | `mps` | `vqc` | `mean_pool` (w/o multiplicative/attn fusion)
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
    AdditiveMeanPoolFusion,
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
        vqc_qubits: int = 6,
        vqc_layers: int = 2,
        dropout: float = 0.15,
        use_missing_bank: bool = True,
        use_continuous_time: bool = True,
        use_causal_tcn: bool = True,
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type
        self.tokenizer = DisentangledFleximodalTokenizer(
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            token_dim=token_dim,
            dropout=dropout,
            use_missing_bank=use_missing_bank,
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
        elif fusion_type == "mean_pool":
            self.fusion = AdditiveMeanPoolFusion(
                token_dim=token_dim,
                num_modalities=num_m,
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

        self.temporal = ContinuousTimeMTANDTCN(
            d_model=token_dim,
            num_heads=num_heads,
            dilations=dilations,
            dropout=dropout,
            use_continuous_time=use_continuous_time,
            use_causal_tcn=use_causal_tcn,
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
    """Curriculum missing-modality trainer with ablation controls & VoI explainability."""

    def __init__(
        self,
        fusion_type: str = "cross_attn",
        shared_dim: int = 24,
        specific_dim: int = 24,
        token_dim: int = 32,
        mps_bond_dim: int = 8,
        vqc_qubits: int = 6,
        vqc_layers: int = 2,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 1.5e-3,
        jsd_weight: float = 0.10,
        coral_weight: float = 0.08,
        curriculum_max_drop: float = 0.50,
        use_missing_bank: bool = True,
        use_continuous_time: bool = True,
        use_causal_tcn: bool = True,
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
        self.jsd_weight = jsd_weight if use_missing_bank else 0.0
        self.coral_weight = coral_weight
        self.curriculum_max_drop = curriculum_max_drop
        self.use_missing_bank = use_missing_bank
        self.use_continuous_time = use_continuous_time
        self.use_causal_tcn = use_causal_tcn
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
            use_missing_bank=self.use_missing_bank,
            use_continuous_time=self.use_continuous_time,
            use_causal_tcn=self.use_causal_tcn,
        ).to(self.device)

    def count_parameters(self) -> int:
        net = self.model if self.model is not None else self._build_model()
        return sum(p.numel() for p in net.parameters() if p.requires_grad)

    def fit(
        self,
        train_trajectories: Sequence[PatientTrajectory],
        val_trajectories: Optional[Sequence[PatientTrajectory]] = None,
        unlabeled_target_trajectories: Optional[Sequence[PatientTrajectory]] = None,
    ) -> "QNeuroFusionTrainer":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.model = self._build_model()
        pos = sum(t.label for t in train_trajectories)
        neg = max(1, len(train_trajectories) - pos)
        pos_weight = torch.tensor([min(4.0, max(0.5, neg / max(1, pos)))], device=self.device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        target_loader = None
        if unlabeled_target_trajectories:
            t_ds = TrajectoryDataset(unlabeled_target_trajectories, training_mod_drop_prob=0.0)
            target_loader = DataLoader(t_ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_trajectories)

        best_val_loss = float("inf")
        best_state = None

        for ep in range(self.epochs):
            drop_p = self.curriculum_max_drop * min(1.0, ep / max(1.0, 0.7 * self.epochs))
            train_ds = TrajectoryDataset(train_trajectories, training_mod_drop_prob=drop_p)
            loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_trajectories)
            target_iter = iter(target_loader) if target_loader is not None else None

            self.model.train()
            for batch in loader:
                optimizer.zero_grad()
                out = self.model(batch, self.device)
                cls_loss = bce(out["logits"], batch["labels"].to(self.device))
                loss = cls_loss + self.jsd_weight * out["align_loss"]

                if target_iter is not None:
                    try:
                        t_batch = next(target_iter)
                    except StopIteration:
                        target_iter = iter(target_loader)
                        t_batch = next(target_iter)
                    t_out = self.model(t_batch, self.device)
                    loss = loss + self.coral_weight * coral_alignment_loss(out["traj_repr"], t_out["traj_repr"])

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()

            scheduler.step()

            if val_trajectories is not None and len(val_trajectories) >= 8:
                val_logits = self._raw_logits(val_trajectories)
                val_y = torch.tensor([t.label for t in val_trajectories], dtype=torch.float32)
                v_loss = float(nn.functional.binary_cross_entropy_with_logits(val_logits, val_y).item())
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = copy.deepcopy(self.model.state_dict())

        if best_state is not None:
            self.model.load_state_dict(best_state)

        if val_trajectories is not None and len(val_trajectories) >= 8:
            self.calibrate_temperature(val_trajectories)

        return self

    @torch.no_grad()
    def _raw_logits(self, trajectories: Sequence[PatientTrajectory]) -> torch.Tensor:
        assert self.model is not None
        self.model.eval()
        ds = TrajectoryDataset(trajectories, training_mod_drop_prob=0.0)
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_trajectories)
        logits_all = []
        for batch in loader:
            out = self.model(batch, self.device)
            logits_all.append(out["logits"].cpu())
        return torch.cat(logits_all, dim=0)

    def calibrate_temperature(self, cal_trajectories: Sequence[PatientTrajectory]) -> float:
        logits = self._raw_logits(cal_trajectories)
        labels = torch.tensor([t.label for t in cal_trajectories], dtype=torch.float32)
        log_temp = nn.Parameter(torch.zeros(1))
        opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=40)

        def _closure():
            opt.zero_grad()
            temp = torch.exp(log_temp).clamp(min=0.2, max=5.0)
            loss = nn.functional.binary_cross_entropy_with_logits(logits / temp, labels)
            loss.backward()
            return loss

        opt.step(_closure)
        self.temperature = float(torch.exp(log_temp).clamp(min=0.2, max=5.0).item())
        return self.temperature

    @torch.no_grad()
    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        logits = self._raw_logits(trajectories)
        probs = torch.sigmoid(logits / self.temperature).numpy()
        return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float64)

    @torch.no_grad()
    def rank_missing_modalities_voi(
        self,
        standardized_trajectory: PatientTrajectory,
        modality_costs_inr: Optional[Dict[str, float]] = None,
    ) -> list[Dict[str, object]]:
        """Rank absent modalities by counterfactual risk swing and utility-per-cost."""
        assert self.model is not None
        self.model.eval()
        costs = modality_costs_inr or {"fluid": 3500.0, "genetics": 4000.0, "mri": 12000.0, "cognitive": 800.0}
        probe_grid = (-1.25, -0.5, 0.0, 0.5, 1.25)

        recs = []
        for m in MODALITY_ORDER:
            if m == "vascular_demo":
                continue
            is_obs = bool(standardized_trajectory.modality_masks[m][-1] > 0.5)
            if not is_obs:
                cf_probs = []
                for z_probe in probe_grid:
                    tr_cf = copy.deepcopy(standardized_trajectory)
                    tr_cf.features[m][-1, :] = z_probe
                    tr_cf.feature_masks[m][-1, :] = 1.0
                    tr_cf.modality_masks[m][-1] = 1.0
                    cf_b = collate_trajectories([tr_cf])
                    cf_logit = self.model(cf_b, self.device)["logits"]
                    cf_probs.append(float(torch.sigmoid(cf_logit / self.temperature).cpu().item()))
                voi_swing = float(max(cf_probs) - min(cf_probs))
                cost_k = max(0.5, costs.get(m, 5000.0) / 1000.0)
                recs.append(
                    {
                        "modality": m,
                        "expected_risk_swing": round(voi_swing, 4),
                        "cost_inr": float(costs.get(m, 5000.0)),
                        "utility_per_1k_inr": round(voi_swing / cost_k, 5),
                    }
                )
        recs.sort(key=lambda d: (d["utility_per_1k_inr"], d["expected_risk_swing"]), reverse=True)
        return recs

    @torch.no_grad()
    def explain_patient(self, trajectory: PatientTrajectory, mc_samples: int = 12) -> Dict[str, object]:
        """Generate rich clinical/assistive explainability payload for a single patient."""
        assert self.model is not None
        self.model.eval()
        batch = collate_trajectories([trajectory])
        det_out = self.model(batch, self.device)
        base_prob = float(torch.sigmoid(det_out["logits"] / self.temperature).cpu().item())

        mod_w = det_out["mod_weights"][0].cpu().numpy()
        vis_w = det_out["visit_weights"][0].cpu().numpy()
        avg_mod_salience = (mod_w * vis_w[:, None]).sum(axis=0)

        self.model.train()
        mc_probs = []
        for _ in range(mc_samples):
            mc_out = self.model(batch, self.device)
            mc_probs.append(float(torch.sigmoid(mc_out["logits"] / self.temperature).cpu().item()))
        self.model.eval()
        epistemic_std = float(np.std(mc_probs))

        modality_status = {}
        for idx, m in enumerate(MODALITY_ORDER):
            modality_status[m] = {
                "observed_at_latest": bool(trajectory.modality_masks[m][-1] > 0.5),
                "salience_weight": round(float(avg_mod_salience[idx]), 4),
            }

        missing_recommendations = self.rank_missing_modalities_voi(trajectory)

        return {
            "subject_id": trajectory.subject_id,
            "predicted_risk": round(base_prob, 4),
            "epistemic_uncertainty_std": round(epistemic_std, 4),
            "visit_times_years": [round(float(t), 2) for t in trajectory.times_years],
            "visit_importance": [round(float(w), 4) for w in vis_w],
            "modality_breakdown": modality_status,
            "recommended_next_tests": missing_recommendations,
        }
