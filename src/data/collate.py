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


def get_patient_kfold_splits(
    trajectories: Sequence[PatientTrajectory],
    n_splits: int = 5,
    cal_fraction: float = 0.25,
    seed: int = 42,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Return `(train_idx, cal_idx, test_idx)` strictly partitioned at the patient level.

    Jointly stratifies on `(label, edu_stratum)` when cell counts allow, falling back
    cleanly to `label` stratification on smaller subsets so zero subject leakage occurs.
    """
    subj_ids = [t.subject_id for t in trajectories]
    if len(set(subj_ids)) != len(subj_ids):
        raise ValueError("Duplicate subject_ids detected! Trajectories must be 1-per-patient.")

    labels = np.array([t.label for t in trajectories])
    joint_strata = np.array([f"{t.label}_{t.edu_stratum}" for t in trajectories])
    _, counts = np.unique(joint_strata, return_counts=True)
    strat_target = joint_strata if counts.min() >= n_splits * 2 else labels

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[Tuple[List[int], List[int], List[int]]] = []

    for fold_i, (dev_idx, test_idx) in enumerate(skf.split(np.zeros(len(trajectories)), strat_target)):
        dev_target = strat_target[dev_idx]
        _, dev_counts = np.unique(dev_target, return_counts=True)
        inner_target = dev_target if dev_counts.min() >= 2 else labels[dev_idx]

        sss = StratifiedShuffleSplit(n_splits=1, test_size=cal_fraction, random_state=seed + fold_i)
        rel_train, rel_cal = next(sss.split(np.zeros(len(dev_idx)), inner_target))
        train_idx = dev_idx[rel_train].tolist()
        cal_idx = dev_idx[rel_cal].tolist()
        folds.append((train_idx, cal_idx, test_idx.tolist()))

    return folds


def apply_modality_dropout(
    trajectories: Sequence[PatientTrajectory],
    drop_prob: float,
    seed: int = 42,
    protected_modalities: Tuple[str, ...] = ("vascular_demo",),
) -> List[PatientTrajectory]:
    """Simulate additional random sensor/modality dropout at inference or evaluation time."""
    if drop_prob <= 0.0:
        return [copy.deepcopy(t) for t in trajectories]
    rng = np.random.default_rng(seed)
    dropped: List[PatientTrajectory] = []

    for tr in trajectories:
        tr_c = copy.deepcopy(tr)
        num_v = tr_c.num_visits
        for m in MODALITY_ORDER:
            if m in protected_modalities:
                continue
            keep = (rng.random(num_v) >= drop_prob).astype(np.float32)
            tr_c.modality_masks[m] = tr_c.modality_masks[m] * keep
            tr_c.feature_masks[m] = tr_c.feature_masks[m] * keep[:, None]
            tr_c.features[m] = tr_c.features[m] * keep[:, None]
        dropped.append(tr_c)
    return dropped


class TrajectoryDataset(Dataset):
    """PyTorch Dataset wrapping standardized `PatientTrajectory` sequences."""

    def __init__(
        self,
        trajectories: Sequence[PatientTrajectory],
        training_mod_drop_prob: float = 0.0,
    ) -> None:
        self.trajectories = list(trajectories)
        self.training_mod_drop_prob = float(training_mod_drop_prob)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> PatientTrajectory:
        tr = self.trajectories[idx]
        if self.training_mod_drop_prob <= 0.0:
            return tr
        tr_c = copy.deepcopy(tr)
        num_v = tr_c.num_visits
        for m in MODALITY_ORDER:
            if m == "vascular_demo":
                continue
            keep = (np.random.rand(num_v) >= self.training_mod_drop_prob).astype(np.float32)
            tr_c.modality_masks[m] *= keep
            tr_c.feature_masks[m] *= keep[:, None]
            tr_c.features[m] *= keep[:, None]
        return tr_c


def collate_trajectories(batch: Sequence[PatientTrajectory]) -> Dict[str, object]:
    """Pad variable-length longitudinal patient records into batch tensors."""
    bsz = len(batch)
    max_t = max(tr.num_visits for tr in batch)

    times = torch.zeros((bsz, max_t), dtype=torch.float32)
    deltas = torch.zeros((bsz, max_t), dtype=torch.float32)
    visit_mask = torch.zeros((bsz, max_t), dtype=torch.float32)
    lengths = torch.zeros((bsz,), dtype=torch.long)
    labels = torch.zeros((bsz,), dtype=torch.float32)
    event_times = torch.zeros((bsz,), dtype=torch.float32)

    features = {
        m: torch.zeros((bsz, max_t, MODALITY_DIMS[m]), dtype=torch.float32) for m in MODALITY_ORDER
    }
    feature_masks = {
        m: torch.zeros((bsz, max_t, MODALITY_DIMS[m]), dtype=torch.float32) for m in MODALITY_ORDER
    }
    modality_masks = {
        m: torch.zeros((bsz, max_t), dtype=torch.float32) for m in MODALITY_ORDER
    }

    edu_strata: List[str] = []
    sex_strata: List[str] = []
    age_strata: List[str] = []
    subject_ids: List[str] = []

    for i, tr in enumerate(batch):
        v = tr.num_visits
        lengths[i] = v
        times[i, :v] = torch.from_numpy(tr.times_years)
        deltas[i, :v] = torch.from_numpy(tr.deltas_years)
        visit_mask[i, :v] = 1.0
        labels[i] = float(tr.label)
        event_times[i] = float(tr.event_time_years)

        for m in MODALITY_ORDER:
            features[m][i, :v] = torch.from_numpy(tr.features[m])
            feature_masks[m][i, :v] = torch.from_numpy(tr.feature_masks[m])
            modality_masks[m][i, :v] = torch.from_numpy(tr.modality_masks[m])

        edu_strata.append(tr.edu_stratum)
        sex_strata.append(tr.sex_stratum)
        age_strata.append(tr.age_stratum)
        subject_ids.append(tr.subject_id)

    return {
        "features": features,
        "feature_masks": feature_masks,
        "modality_masks": modality_masks,
        "times": times,
        "deltas": deltas,
        "visit_mask": visit_mask,
        "lengths": lengths,
        "labels": labels,
        "event_times": event_times,
        "edu_strata": edu_strata,
        "sex_strata": sex_strata,
        "age_strata": age_strata,
        "subject_ids": subject_ids,
    }
