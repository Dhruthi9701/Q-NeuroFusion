"""Phase 1 Classical, Survival, and Temporal Deep Learning Baselines.

Priority 2 Guarantee (Strict Budget & Split Parity):
Every baseline (`XGBoost`, `CoxPH`, `GRU-D`, `Vanilla Transformer`) trains strictly
on `train_trajectories` (never peeking at `val_trajectories`), and neural baselines use
the exact same epoch budget (`epochs=40`), batch size (`32`), learning rate (`1.5e-3`),
validation checkpoint selection, and post-hoc L-BFGS temperature calibration on
`val_trajectories` as Q-NeuroFusion.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.collate import TrajectoryDataset, collate_trajectories
from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory

TOTAL_RAW_DIM = sum(MODALITY_DIMS[m] for m in MODALITY_ORDER)


def extract_tabular_trajectory_summaries(
    trajectories: Sequence[PatientTrajectory],
    preserve_nan_for_trees: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summarize irregular longitudinal trajectories into fixed-length tabular vectors."""
    rows = []
    labels = np.zeros(len(trajectories), dtype=np.int64)
    event_times = np.zeros(len(trajectories), dtype=np.float64)

    for idx, tr in enumerate(trajectories):
        labels[idx] = tr.label
        event_times[idx] = max(0.1, float(tr.event_time_years))
        feat_vec = []
        span = max(0.25, float(tr.times_years[-1] - tr.times_years[0])) if tr.num_visits > 1 else 1.0

        for m in MODALITY_ORDER:
            x = tr.features[m]
            mask = tr.feature_masks[m]
            for d in range(MODALITY_DIMS[m]):
                obs_idx = np.where(mask[:, d] > 0.5)[0]
                obs_frac = float(len(obs_idx)) / float(tr.num_visits)
                if len(obs_idx) == 0:
                    fill = np.nan if preserve_nan_for_trees else 0.0
                    feat_vec.extend([fill, fill, 0.0, 0.0])
                elif len(obs_idx) == 1:
                    val = float(x[obs_idx[0], d])
                    feat_vec.extend([val, val, 0.0, obs_frac])
                else:
                    v_first = float(x[obs_idx[0], d])
                    v_last = float(x[obs_idx[-1], d])
                    dt = max(0.25, float(tr.times_years[obs_idx[-1]] - tr.times_years[obs_idx[0]]))
                    slope = (v_last - v_first) / dt
                    feat_vec.extend([v_first, v_last, slope, obs_frac])

        feat_vec.extend([float(tr.num_visits), span])
        rows.append(feat_vec)

    return np.asarray(rows, dtype=np.float32), labels, event_times


class XGBoostBaseline:
    """Gradient-boosted decision trees trained strictly on `train_trajectories`."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        from xgboost import XGBClassifier

        self.model = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        )

    def fit(
        self,
        train_trajectories: Sequence[PatientTrajectory],
        val_trajectories: Optional[Sequence[PatientTrajectory]] = None,
    ) -> "XGBoostBaseline":
        x_tr, y_tr, _ = extract_tabular_trajectory_summaries(train_trajectories, preserve_nan_for_trees=True)
        if val_trajectories is not None and len(val_trajectories) >= 8:
            x_val, y_val, _ = extract_tabular_trajectory_summaries(val_trajectories, preserve_nan_for_trees=True)
            self.model.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)
        else:
            self.model.fit(x_tr, y_tr)
        return self

    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        x_te, _, _ = extract_tabular_trajectory_summaries(trajectories, preserve_nan_for_trees=True)
        probs = self.model.predict_proba(x_te)[:, 1]
        return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float64)


class CoxPHBaseline:
    """Penalized Cox Proportional Hazards model predicting 36-month conversion risk."""

    def __init__(self, horizon_years: float = 3.0, penalizer: float = 0.5) -> None:
        self.horizon_years = horizon_years
        self.penalizer = penalizer
        self.cph = None
        self.keep_cols: list[str] = []

    def fit(
        self,
        train_trajectories: Sequence[PatientTrajectory],
        val_trajectories: Optional[Sequence[PatientTrajectory]] = None,
    ) -> "CoxPHBaseline":
        from lifelines import CoxPHFitter

        x_tr, y_tr, t_tr = extract_tabular_trajectory_summaries(train_trajectories, preserve_nan_for_trees=False)
        cols = [f"f_{i}" for i in range(x_tr.shape[1])]
        df = pd.DataFrame(x_tr, columns=cols)
        stds = df.std(axis=0)
        self.keep_cols = stds[stds > 1e-4].index.tolist()
        df = df[self.keep_cols].copy()
        df["duration"] = t_tr
        df["event"] = y_tr

        self.cph = CoxPHFitter(penalizer=self.penalizer)
        self.cph.fit(df, duration_col="duration", event_col="event")
        return self

    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        x_te, _, _ = extract_tabular_trajectory_summaries(trajectories, preserve_nan_for_trees=False)
        cols = [f"f_{i}" for i in range(x_te.shape[1])]
        df = pd.DataFrame(x_te, columns=cols)[self.keep_cols]
        surv_df = self.cph.predict_survival_function(df, times=[self.horizon_years])
        surv_prob = surv_df.iloc[0].to_numpy(dtype=np.float64)
        return np.clip(1.0 - surv_prob, 1e-6, 1.0 - 1e-6)


def _concat_modalities(batch: Dict[str, object], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    x_list = [batch["features"][m].to(device) for m in MODALITY_ORDER]
    m_list = [batch["feature_masks"][m].to(device) for m in MODALITY_ORDER]
    return torch.cat(x_list, dim=-1), torch.cat(m_list, dim=-1)


class GRUDNet(nn.Module):
    """GRU-D: Irregular clinical time-series RNN with learnable exponential decay."""

    def __init__(self, input_dim: int = TOTAL_RAW_DIM, hidden_dim: int = 48, dropout: float = 0.15) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.decay_x = nn.Linear(1, input_dim)
        self.decay_h = nn.Linear(1, hidden_dim)
        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: Dict[str, object], device: torch.device) -> torch.Tensor:
        x, mask = _concat_modalities(batch, device)
        deltas = batch["deltas"].to(device)
        visit_mask = batch["visit_mask"].to(device)
        bsz, max_t, _ = x.shape

        h = torch.zeros((bsz, self.hidden_dim), device=device)
        x_last = torch.zeros((bsz, self.input_dim), device=device)

        for t in range(max_t):
            dt = deltas[:, t : t + 1]
            gamma_x = torch.exp(-torch.relu(self.decay_x(dt)))
            gamma_h = torch.exp(-torch.relu(self.decay_h(dt)))

            m_t = mask[:, t, :]
            x_t = x[:, t, :]
            x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * x_last)
            x_last = torch.where(m_t > 0.5, x_t, x_last)

            h_decayed = h * gamma_h
            h_cand = self.gru_cell(torch.cat([x_hat, m_t], dim=-1), h_decayed)
            v_m = visit_mask[:, t : t + 1]
            h = v_m * h_cand + (1.0 - v_m) * h

        return self.head(h).squeeze(-1)


class VanillaTransformerNet(nn.Module):
    """Standard discrete-index Transformer over concatenated multimodal inputs + masks."""

    def __init__(
        self,
        input_dim: int = TOTAL_RAW_DIM,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim * 2, d_model)
        self.pos_emb = nn.Embedding(32, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, batch: Dict[str, object], device: torch.device) -> torch.Tensor:
        x, mask = _concat_modalities(batch, device)
        visit_mask = batch["visit_mask"].to(device)
        bsz, max_t, _ = x.shape

        pos_ids = torch.arange(max_t, device=device).unsqueeze(0).expand(bsz, max_t).clamp(max=31)
        tokens = self.in_proj(torch.cat([x, mask], dim=-1)) + self.pos_emb(pos_ids)
        key_padding_mask = visit_mask < 0.5
        encoded = self.encoder(tokens, src_key_padding_mask=key_padding_mask)

        denom = visit_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (encoded * visit_mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(pooled).squeeze(-1)


class TorchTemporalBaselineWrapper:
    """Equal-budget trainer (`epochs`, `lr`, `batch_size`, val checkpoint + temperature scaling)."""

    def __init__(
        self,
        arch: str = "grud",
        epochs: int = 40,
        lr: float = 1.5e-3,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        self.arch = arch
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: nn.Module | None = None
        self.temperature: float = 1.0

    def count_parameters(self) -> int:
        if self.net is None:
            tmp = GRUDNet() if self.arch == "grud" else VanillaTransformerNet()
            return sum(p.numel() for p in tmp.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def fit(
        self,
        train_trajectories: Sequence[PatientTrajectory],
        val_trajectories: Optional[Sequence[PatientTrajectory]] = None,
    ) -> "TorchTemporalBaselineWrapper":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if self.arch == "grud":
            self.net = GRUDNet().to(self.device)
        elif self.arch == "vanilla_transformer":
            self.net = VanillaTransformerNet().to(self.device)
        else:
            raise ValueError(f"Unknown baseline arch: {self.arch}")

        pos = sum(t.label for t in train_trajectories)
        neg = max(1, len(train_trajectories) - pos)
        pos_weight = torch.tensor([min(4.0, max(0.5, neg / max(1, pos)))], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        ds = TrajectoryDataset(train_trajectories, training_mod_drop_prob=0.0)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_trajectories)

        best_val_loss = float("inf")
        best_state = None

        for _ in range(self.epochs):
            self.net.train()
            for batch in loader:
                optimizer.zero_grad()
                logits = self.net(batch, self.device)
                loss = criterion(logits, batch["labels"].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            if val_trajectories is not None and len(val_trajectories) >= 8:
                val_logits = self._raw_logits(val_trajectories)
                val_y = torch.tensor([t.label for t in val_trajectories], dtype=torch.float32)
                v_loss = float(nn.functional.binary_cross_entropy_with_logits(val_logits, val_y).item())
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = copy.deepcopy(self.net.state_dict())

        if best_state is not None:
            self.net.load_state_dict(best_state)

        if val_trajectories is not None and len(val_trajectories) >= 8:
            logits = self._raw_logits(val_trajectories)
            labels = torch.tensor([t.label for t in val_trajectories], dtype=torch.float32)
            log_temp = nn.Parameter(torch.zeros(1))
            opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=40)

            def _closure():
                opt.zero_grad()
                temp = torch.exp(log_temp).clamp(min=0.2, max=5.0)
                l_cal = nn.functional.binary_cross_entropy_with_logits(logits / temp, labels)
                l_cal.backward()
                return l_cal

            opt.step(_closure)
            self.temperature = float(torch.exp(log_temp).clamp(min=0.2, max=5.0).item())

        return self

    @torch.no_grad()
    def _raw_logits(self, trajectories: Sequence[PatientTrajectory]) -> torch.Tensor:
        assert self.net is not None
        self.net.eval()
        ds = TrajectoryDataset(trajectories, training_mod_drop_prob=0.0)
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_trajectories)
        out = []
        for batch in loader:
            out.append(self.net(batch, self.device).cpu())
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        logits = self._raw_logits(trajectories)
        probs = torch.sigmoid(logits / self.temperature).numpy()
        return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float64)
