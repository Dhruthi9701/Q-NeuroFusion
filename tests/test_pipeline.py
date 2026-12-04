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
    trajs = load_oasis2_trajectories(exclude_cdr_leakage=True, obs_window_years=3.0)
    assert len(trajs) == 150
    for tr in trajs:
        assert tr.num_visits >= 1
        assert float(tr.times_years[-1]) <= 3.0 + 1e-5
        assert np.all(np.diff(tr.times_years) >= -1e-6)
        assert np.all(tr.feature_masks["cognitive"][:, 1] == 0.0)
        assert np.all(tr.features["cognitive"][:, 1] == 0.0)
        assert np.all(tr.modality_masks["fluid"] == 0.0)
        assert np.all(tr.modality_masks["genetics"] == 0.0)


def test_strictly_causal_mtand_tcn_no_future_leakage():
    torch.manual_seed(0)
    mod = ContinuousTimeMTANDTCN(d_model=16, num_heads=4, dilations=(1, 2, 4), dropout=0.0)
    mod.eval()

    x_clean = torch.randn(2, 5, 16)
    times = torch.tensor([[0.0, 0.5, 1.2, 2.1, 3.0], [0.0, 0.8, 1.9, 2.5, 3.6]])
    deltas = torch.zeros_like(times)
    deltas[:, 1:] = times[:, 1:] - times[:, :-1]
    vmask = torch.ones(2, 5)

    _, seq_clean, _ = mod(x_clean, times, deltas, vmask)

    x_corrupt = x_clean.clone()
    x_corrupt[:, 3:, :] = 999.0
    _, seq_corrupt, _ = mod(x_corrupt, times, deltas, vmask)

    assert torch.allclose(seq_clean[:, :3, :], seq_corrupt[:, :3, :], atol=1e-5)


@pytest.mark.parametrize("fusion_type", ["cross_attn", "mps", "vqc", "mean_pool"])
def test_all_fusion_backbones_forward_backward_and_explain(fusion_type: str):
    cohort = generate_fleximodal_cohort(n_subjects=24, cohort_type="indian_sim", seed=11)
    scaler = TrajectoryStandardizer().fit(cohort[:16])
    train_tr = scaler.transform(cohort[:16])
    test_tr = scaler.transform(cohort[16:])

    net = QNeuroFusionNet(
        shared_dim=12,
        specific_dim=12,
        token_dim=16,
        num_heads=4,
        fusion_type=fusion_type,
        mps_bond_dim=4,
        vqc_qubits=4,
        vqc_layers=1,
    )
    batch = collate_trajectories(train_tr[:6])
    out = net(batch, torch.device("cpu"))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], batch["labels"]) + 0.1 * out["align_loss"]
    loss.backward()

    assert torch.isfinite(loss)
    grad_norms = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0

    trainer = QNeuroFusionTrainer(
        fusion_type=fusion_type,
        shared_dim=12,
        specific_dim=12,
        token_dim=16,
        mps_bond_dim=4,
        vqc_qubits=4,
        vqc_layers=1,
        epochs=2,
        batch_size=8,
        seed=11,
    ).fit(train_tr, val_trajectories=test_tr)

    probs = trainer.predict_proba(test_tr)
    assert probs.shape == (len(test_tr),)
    assert np.all((probs > 0.0) & (probs < 1.0))

    expl = trainer.explain_patient(copy.deepcopy(test_tr[0]), mc_samples=4)
    assert "predicted_risk" in expl and "recommended_next_tests" in expl


def test_component_ablation_switches():
    cohort = generate_fleximodal_cohort(n_subjects=20, cohort_type="western_sim", seed=21)
    scaler = TrajectoryStandardizer().fit(cohort[:14])
    tr = scaler.transform(cohort[:14])
    va = scaler.transform(cohort[14:])

    for kwargs in [
        {"use_missing_bank": False},
        {"use_continuous_time": False},
        {"use_causal_tcn": False},
        {"fusion_type": "mean_pool"},
    ]:
        trainer = QNeuroFusionTrainer(
            shared_dim=12,
            specific_dim=12,
            token_dim=16,
            epochs=2,
            batch_size=8,
            seed=21,
            **kwargs,
        ).fit(tr, val_trajectories=va)
        p = trainer.predict_proba(va)
        assert p.shape == (len(va),) and np.all(np.isfinite(p))


def test_mondrian_conformal_coverage_and_delong():
    rng = np.random.default_rng(99)
    n = 600
    strata = rng.choice(["low_edu", "mid_edu", "high_edu"], size=n, p=[0.3, 0.4, 0.3])
    y = rng.binomial(1, 0.4, size=n)
    good_probs = np.clip(np.where(y == 1, rng.beta(5, 2, size=n), rng.beta(2, 5, size=n)), 0.01, 0.99)
    rand_probs = rng.uniform(0.01, 0.99, size=n)

    dl = delong_roc_test(y, good_probs, rand_probs)
    assert dl["auc_a"] > 0.80 and dl["p_value"] < 1e-6

    mcp = MondrianConformalTriage(alpha=0.10, mondrian=True).calibrate(y[:300], good_probs[:300], strata[:300])
    psets, zones = mcp.predict_sets(good_probs[300:], strata[300:])
    audit = evaluate_triage_and_fairness(y[300:], psets, zones, strata[300:])
    assert audit["overall_coverage"] >= 0.85
    assert audit["worst_group_coverage"] >= 0.80


def test_quantum_concentration_diagnostics_runs():
    res = run_quantum_concentration_diagnostics(qubit_grid=(4, 8), n_pairs=10, n_grad_trials=8, n_layers=2, seed=3)
    assert len(res) == 2
    assert res[1]["kernel_offdiag_var"] < res[0]["kernel_offdiag_var"]
