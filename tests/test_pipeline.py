"""Comprehensive unit & methodological integrity test suite for Q-NeuroFusion v2."""

from __future__ import annotations

import copy
import numpy as np
import pytest
import torch

from src.data.collate import (
    TrajectoryStandardizer,
    collate_trajectories,
    get_patient_kfold_splits,
)
from src.data.oasis_loader import load_oasis2_trajectories
from src.data.synthetic_cohorts import generate_fleximodal_cohort
from src.evaluation.quantum_diag import run_quantum_concentration_diagnostics
from src.evaluation.stats_tests import delong_roc_test
from src.models.neurofusion_net import QNeuroFusionNet, QNeuroFusionTrainer
from src.models.temporal.mtand_tcn import ContinuousTimeMTANDTCN
from src.uncertainty.conformal import MondrianConformalTriage
from src.uncertainty.triage_policy import evaluate_triage_and_fairness


def test_patient_splits_have_zero_subject_leakage():
    cohort = generate_fleximodal_cohort(n_subjects=120, cohort_type="western_sim", seed=7)
    folds = get_patient_kfold_splits(cohort, n_splits=5, cal_fraction=0.25, seed=7)
    assert len(folds) == 5

    for train_idx, cal_idx, test_idx in folds:
        tr_ids = {cohort[i].subject_id for i in train_idx}
        ca_ids = {cohort[i].subject_id for i in cal_idx}
        te_ids = {cohort[i].subject_id for i in test_idx}

        assert tr_ids.isdisjoint(ca_ids)
        assert tr_ids.isdisjoint(te_ids)
        assert ca_ids.isdisjoint(te_ids)
        assert len(tr_ids) + len(ca_ids) + len(te_ids) == len(cohort)

        scaler = TrajectoryStandardizer().fit([cohort[i] for i in train_idx])
        norm_test = scaler.transform([cohort[i] for i in test_idx])
        for pat in norm_test:
            for m, arr in pat.features.items():
                assert not np.isnan(arr).any(), f"NaN found in modality {m}"
                unobs = pat.feature_masks[m] < 0.5
                assert np.allclose(arr[unobs], 0.0)


def test_real_oasis2_download_and_cdr_leakage_guard():
    trajs = load_oasis2_trajectories(exclude_cdr_leakage=True)
    assert len(trajs) == 150
    for tr in trajs:
        assert tr.num_visits >= 1
        assert np.all(np.diff(tr.times_years) >= -1e-6)
        # Verify CDR (cognitive index 1) is strictly masked out to prevent target leakage
        assert np.all(tr.feature_masks["cognitive"][:, 1] == 0.0)
        assert np.all(tr.features["cognitive"][:, 1] == 0.0)
        # Fluid & genetics should be cleanly marked absent
        assert np.all(tr.modality_masks["fluid"] == 0.0)
        assert np.all(tr.modality_masks["genetics"] == 0.0)
