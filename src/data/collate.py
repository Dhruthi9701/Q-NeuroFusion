"""Leak-free standardization, patient-level stratified splitting, and PyTorch batching."""

from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory


class TrajectoryStandardizer:
    """Fit z-score scalers strictly on observed entries of training-fold subjects."""

    def __init__(self) -> None:
        self.means: Dict[str, np.ndarray] = {}
        self.stds: Dict[str, np.ndarray] = {}
        self._fitted = False

    def fit(self, train_trajectories: Sequence[PatientTrajectory]) -> "TrajectoryStandardizer":
        for m in MODALITY_ORDER:
            dim = MODALITY_DIMS[m]
            sums = np.zeros(dim, dtype=np.float64)
            sq_sums = np.zeros(dim, dtype=np.float64)
            counts = np.zeros(dim, dtype=np.float64)

            for tr in train_trajectories:
                x = tr.features[m].astype(np.float64)
                mask = tr.feature_masks[m].astype(np.float64)
                sums += (x * mask).sum(axis=0)
                sq_sums += ((x**2) * mask).sum(axis=0)
                counts += mask.sum(axis=0)

            safe_counts = np.maximum(counts, 1.0)
            mean = sums / safe_counts
            var = np.maximum(sq_sums / safe_counts - mean**2, 1e-6)
            std = np.sqrt(var)
            # Where a feature was never observed in training, keep mean=0, std=1
            mean[counts == 0] = 0.0
            std[counts == 0] = 1.0

            self.means[m] = mean.astype(np.float32)
            self.stds[m] = std.astype(np.float32)

        self._fitted = True
        return self

    def transform(self, trajectories: Sequence[PatientTrajectory]) -> List[PatientTrajectory]:
        if not self._fitted:
            raise RuntimeError("TrajectoryStandardizer must be fit on training subjects first.")
        out: List[PatientTrajectory] = []
        for tr in trajectories:
            tr_copy = copy.deepcopy(tr)
            for m in MODALITY_ORDER:
                mask = tr_copy.feature_masks[m]
                normed = (tr_copy.features[m] - self.means[m]) / self.stds[m]
                tr_copy.features[m] = (normed * mask).astype(np.float32)
            out.append(tr_copy)
        return out
