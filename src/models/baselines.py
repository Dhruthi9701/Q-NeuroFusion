"""Phase 1 Classical, Survival, and Temporal Deep Learning Baselines.

Includes:
1. Summary Trajectory Feature Extractor (baseline, last-observed, rate-of-change slopes, masks)
2. `XGBoostBaseline` (Gradient Boosted Trees with native missing-value routing)
3. `CoxPHBaseline` (Penalized Cox Proportional Hazards predicting 3-year conversion risk)
4. `GRUDBaseline` (Che et al., 2018 - Exponential time-decay irregular clinical RNN)
5. `VanillaLongitudinalTransformer` (Concatenated inputs + discrete index positional encoding)
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple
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
    """Summarize irregular longitudinal trajectories into rich fixed-length tabular vectors.

    Per canonical feature, computes:
      - first observed value
      - last observed value
      - annualized slope (last - first) / max(dt, 0.25)
      - observation ratio across visits
    Plus trajectory-level summary metadata (num_visits, total_span_years).
    """
    rows = []
    labels = np.zeros(len(trajectories), dtype=np.int64)
    event_times = np.zeros(len(trajectories), dtype=np.float64)

    for idx, tr in enumerate(trajectories):
        labels[idx] = tr.label
        event_times[idx] = max(0.1, float(tr.event_time_years))
        feat_vec = []
        span = max(0.25, float(tr.times_years[-1] - tr.times_years[0])) if tr.num_visits > 1 else 1.0

        for m in MODALITY_ORDER:
            x = tr.features[m]  # (T, D_m)
            mask = tr.feature_masks[m]  # (T, D_m)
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
    """Gradient-boosted decision trees over longitudinal trajectory summary features."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        try:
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
        except ImportError:  # pragma: no cover
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, random_state=seed)

    def fit(self, train_trajectories: Sequence[PatientTrajectory]) -> "XGBoostBaseline":
        x_tr, y_tr, _ = extract_tabular_trajectory_summaries(train_trajectories, preserve_nan_for_trees=True)
        self.model.fit(x_tr, y_tr)
        return self

    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        x_te, _, _ = extract_tabular_trajectory_summaries(trajectories, preserve_nan_for_trees=True)
        probs = self.model.predict_proba(x_te)[:, 1]
        return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float64)


class CoxPHBaseline:
    """Penalized Cox Proportional Hazards survival model predicting 3-year conversion risk."""

    def __init__(self, horizon_years: float = 3.0, penalizer: float = 0.5) -> None:
        self.horizon_years = horizon_years
        self.penalizer = penalizer
        self.cph = None
        self.keep_cols: list[str] = []

    def fit(self, train_trajectories: Sequence[PatientTrajectory]) -> "CoxPHBaseline":
        from lifelines import CoxPHFitter

        x_tr, y_tr, t_tr = extract_tabular_trajectory_summaries(train_trajectories, preserve_nan_for_trees=False)
        cols = [f"f_{i}" for i in range(x_tr.shape[1])]
        df = pd.DataFrame(x_tr, columns=cols)
        # Drop near-zero-variance columns to ensure stable Hessian inversion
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
        conv_prob = 1.0 - surv_prob
        return np.clip(conv_prob, 1e-6, 1.0 - 1e-6)


def _concat_modalities(batch: Dict[str, object], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    x_list = [batch["features"][m].to(device) for m in MODALITY_ORDER]
    m_list = [batch["feature_masks"][m].to(device) for m in MODALITY_ORDER]
    return torch.cat(x_list, dim=-1), torch.cat(m_list, dim=-1)


class GRUDNet(nn.Module):
    """GRU-D: Irregular clinical time-series RNN with learnable exponential decay."""

    def __init__(self, input_dim: int = TOTAL_RAW_DIM, hidden_dim: int = 48, dropout: float = 0.2) -> None:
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
        x, mask = _concat_modalities(batch, device)  # (B, T, D)
        deltas = batch["deltas"].to(device)  # (B, T)
        visit_mask = batch["visit_mask"].to(device)  # (B, T)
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
        dropout: float = 0.2,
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
        visit_mask = batch["visit_mask"].to(device)  # (B, T)
        bsz, max_t, _ = x.shape

        pos_ids = torch.arange(max_t, device=device).unsqueeze(0).expand(bsz, max_t).clamp(max=31)
        tokens = self.in_proj(torch.cat([x, mask], dim=-1)) + self.pos_emb(pos_ids)
        key_padding_mask = visit_mask < 0.5
        encoded = self.encoder(tokens, src_key_padding_mask=key_padding_mask)

        denom = visit_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (encoded * visit_mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(pooled).squeeze(-1)


class TorchTemporalBaselineWrapper:
    """Sklearn-like fit / predict_proba trainer for GRU-D and Vanilla Transformer."""

    def __init__(
        self,
        arch: str = "grud",
        epochs: int = 35,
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

    def fit(self, train_trajectories: Sequence[PatientTrajectory]) -> "TorchTemporalBaselineWrapper":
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

        ds = TrajectoryDataset(train_trajectories, training_mod_drop_prob=0.0)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_trajectories)

        self.net.train()
        for _ in range(self.epochs):
            for batch in loader:
                optimizer.zero_grad()
                logits = self.net(batch, self.device)
                loss = criterion(logits, batch["labels"].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                optimizer.step()
        return self

    @torch.no_grad()
    def predict_proba(self, trajectories: Sequence[PatientTrajectory]) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        ds = TrajectoryDataset(trajectories, training_mod_drop_prob=0.0)
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_trajectories)
        probs = []
        for batch in loader:
            logits = self.net(batch, self.device)
            probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs, axis=0).astype(np.float64)
