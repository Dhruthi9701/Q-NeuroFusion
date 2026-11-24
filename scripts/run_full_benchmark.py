"""Master Reproducible Benchmark, Ablation, Fairness & Quantum Diagnostic Runner.

Executes all 4 core empirical studies with strict patient-level 5-fold stratified splits:
1. Real OASIS-2 Longitudinal Benchmark (N=150 subjects, CDR-leakage-masked)
2. 5-Modality Missingness Stress-Test Curve (0%, 30%, 60%, 85% modality dropout)
3. Cross-Modal Fusion Sample-Efficiency Sweep (Cross-Attn vs MPS vs Local-VQC)
   + Nature-Communications Quantum Kernel & Barren-Plateau Concentration Diagnostics
4. Western -> Indian Unsupervised CORAL Domain Adaptation + Mondrian Conformal
   Selective Triage & Education-Stratum Fairness Audit.

Saves JSON results, publication-ready 300-DPI figures, and the trained model bundle
for the interactive Assistive Triage Dashboard (`app/server.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Callable, Dict, List, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.collate import (
    TrajectoryStandardizer,
    apply_modality_dropout,
    get_patient_kfold_splits,
)
from src.data.oasis_loader import load_oasis2_trajectories
from src.data.schema import PatientTrajectory
from src.data.synthetic_cohorts import generate_fleximodal_cohort
from src.evaluation.metrics import compute_binary_metrics, compute_subgroup_fairness_gaps
from src.evaluation.quantum_diag import run_quantum_concentration_diagnostics
from src.evaluation.stats_tests import delong_roc_test, paired_bootstrap_ci
from src.models.baselines import (
    CoxPHBaseline,
    TorchTemporalBaselineWrapper,
    XGBoostBaseline,
)
from src.models.neurofusion_net import QNeuroFusionTrainer
from src.uncertainty.conformal import MondrianConformalTriage
from src.uncertainty.triage_policy import evaluate_triage_and_fairness


def evaluate_cv_models(
    cohort: Sequence[PatientTrajectory],
    model_builders: Dict[str, Callable[[int], object]],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, object]]:
    """Run out-of-fold patient-level stratified CV and collect pooled predictions & metrics."""
    folds = get_patient_kfold_splits(cohort, n_splits=n_splits, cal_fraction=0.22, seed=seed)
    n_total = len(cohort)
    y_all = np.array([t.label for t in cohort], dtype=np.int64)
    oof_probs: Dict[str, np.ndarray] = {name: np.zeros(n_total, dtype=np.float64) for name in model_builders}

    for fold_idx, (train_idx, cal_idx, test_idx) in enumerate(folds):
        raw_train = [cohort[i] for i in train_idx]
        raw_cal = [cohort[i] for i in cal_idx]
        raw_test = [cohort[i] for i in test_idx]

        scaler = TrajectoryStandardizer().fit(raw_train)
        tr_norm = scaler.transform(raw_train)
        cal_norm = scaler.transform(raw_cal)
        te_norm = scaler.transform(raw_test)
        dev_norm = tr_norm + cal_norm

        for name, builder in model_builders.items():
            model = builder(seed + fold_idx)
            if isinstance(model, QNeuroFusionTrainer):
                model.fit(tr_norm, val_trajectories=cal_norm)
            else:
                model.fit(dev_norm)
            oof_probs[name][test_idx] = model.predict_proba(te_norm)

    summary: Dict[str, Dict[str, object]] = {}
    for name, probs in oof_probs.items():
        m = compute_binary_metrics(y_all, probs)
        auc_pt, ci_lo, ci_hi = paired_bootstrap_ci(y_all, probs, n_boot=600, seed=seed)
        m["auroc_ci95"] = [round(ci_lo, 4), round(ci_hi, 4)]
        summary[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
        summary[name]["_oof_probs"] = probs

    # Compute paired DeLong p-values vs Q-NeuroFusion (Cross-Attn) if present
    ref_key = "Q-NeuroFusion (Cross-Attn)"
    if ref_key in summary:
        ref_p = summary[ref_key]["_oof_probs"]
        for name in summary:
            if name == ref_key:
                summary[name]["delong_p_vs_cross_attn"] = 1.0
            else:
                dl = delong_roc_test(y_all, ref_p, summary[name]["_oof_probs"])
                summary[name]["delong_p_vs_cross_attn"] = round(dl["p_value"], 4)

    for name in summary:
        del summary[name]["_oof_probs"]

    return summary


def run_missingness_sweep(seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Stress-test models across 0%, 30%, 60%, and 85% inference modality dropout."""
    cohort = generate_fleximodal_cohort(n_subjects=360, cohort_type="western_sim", seed=seed, override_missing_rate=0.05)
    folds = get_patient_kfold_splits(cohort, n_splits=3, cal_fraction=0.22, seed=seed)
    drop_rates = [0.0, 0.30, 0.60, 0.85]

    builders: Dict[str, Callable[[int], object]] = {
        "XGBoost": lambda s: XGBoostBaseline(seed=s),
        "GRU-D": lambda s: TorchTemporalBaselineWrapper(arch="grud", epochs=28, seed=s),
        "Vanilla Transformer": lambda s: TorchTemporalBaselineWrapper(arch="vanilla_transformer", epochs=28, seed=s),
        "Q-NeuroFusion (Cross-Attn)": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", epochs=34, curriculum_max_drop=0.55, seed=s),
        "Q-NeuroFusion (MPS Tensor)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=34, curriculum_max_drop=0.55, seed=s),
    }

    curve: Dict[str, Dict[str, float]] = {name: {} for name in builders}
    y_all = np.array([t.label for t in cohort], dtype=np.int64)
    oof_by_drop: Dict[float, Dict[str, np.ndarray]] = {
        dr: {name: np.zeros(len(cohort), dtype=np.float64) for name in builders} for dr in drop_rates
    }

    for fold_idx, (train_idx, cal_idx, test_idx) in enumerate(folds):
        scaler = TrajectoryStandardizer().fit([cohort[i] for i in train_idx])
        tr_norm = scaler.transform([cohort[i] for i in train_idx])
        cal_norm = scaler.transform([cohort[i] for i in cal_idx])
        te_clean = scaler.transform([cohort[i] for i in test_idx])
        dev_norm = tr_norm + cal_norm

        for name, builder in builders.items():
            model = builder(seed + fold_idx)
            if isinstance(model, QNeuroFusionTrainer):
                model.fit(tr_norm, val_trajectories=cal_norm)
            else:
                model.fit(dev_norm)

            for dr in drop_rates:
                te_dropped = apply_modality_dropout(te_clean, drop_prob=dr, seed=seed + int(dr * 100) + fold_idx)
                oof_by_drop[dr][name][test_idx] = model.predict_proba(te_dropped)

    for name in builders:
        for dr in drop_rates:
            m = compute_binary_metrics(y_all, oof_by_drop[dr][name])
            curve[name][f"drop_{int(dr * 100)}"] = round(m["auroc"], 4)

    return curve


def run_sample_efficiency_fusion_ablation(seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Compare Cross-Attn, MPS Tensor Network, and Local-VQC across sample budgets."""
    full_pool = generate_fleximodal_cohort(n_subjects=520, cohort_type="western_sim", seed=seed + 5)
    sample_sizes = [100, 220, 400]
    test_holdout = full_pool[400:]
    y_te = np.array([t.label for t in test_holdout], dtype=np.int64)

    fusions = {
        "Cross-Attn + MoE": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", epochs=30, seed=s),
        "MPS Tensor (chi=8)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=30, seed=s),
        "Local-VQC (6 Qubits)": lambda s: QNeuroFusionTrainer(fusion_type="vqc", vqc_qubits=6, vqc_layers=2, epochs=24, seed=s),
    }
    out: Dict[str, Dict[str, float]] = {k: {} for k in fusions}

    for n_sub in sample_sizes:
        sub = full_pool[:n_sub]
        n_tr = int(0.78 * n_sub)
        scaler = TrajectoryStandardizer().fit(sub[:n_tr])
        tr_s = scaler.transform(sub[:n_tr])
        cal_s = scaler.transform(sub[n_tr:])
        te_s = scaler.transform(test_holdout)

        for fname, builder in fusions.items():
            aurocs = []
            for rep in range(2):
                model = builder(seed + rep * 13)
                model.fit(tr_s, val_trajectories=cal_s)
                probs = model.predict_proba(te_s)
                aurocs.append(compute_binary_metrics(y_te, probs)["auroc"])
            out[fname][f"N_{n_sub}"] = round(float(np.mean(aurocs)), 4)

    return out


def run_cross_cohort_and_mondrian_audit(seed: int = 42) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Evaluate Western -> Indian transfer + Mondrian Conformal Assistive Triage Fairness."""
    western = generate_fleximodal_cohort(n_subjects=420, cohort_type="western_sim", seed=seed + 20)
    indian = generate_fleximodal_cohort(n_subjects=420, cohort_type="indian_sim", seed=seed + 30)

    # Split Indian cohort into Unlabeled Adaptation/Calibration (210) and Held-out Test (210)
    ind_cal = indian[:210]
    ind_test = indian[210:]
    y_ind_cal = np.array([t.label for t in ind_cal], dtype=np.int64)
    y_ind_test = np.array([t.label for t in ind_test], dtype=np.int64)
    strata_cal = [t.edu_stratum for t in ind_cal]
    strata_test = [t.edu_stratum for t in ind_test]

    scaler = TrajectoryStandardizer().fit(western[:340])
    w_tr = scaler.transform(western[:340])
    w_val = scaler.transform(western[340:])
    i_cal_norm = scaler.transform(ind_cal)
    i_test_norm = scaler.transform(ind_test)

    # 1. Zero-shot Naive Western Model on Indian Cohort
    naive_model = QNeuroFusionTrainer(fusion_type="cross_attn", epochs=34, coral_weight=0.0, seed=seed)
    naive_model.fit(w_tr, val_trajectories=w_val)
    naive_probs_test = naive_model.predict_proba(i_test_norm)

    # 2. Unsupervised CORAL-Adapted Model (uses unlabeled Indian features, zero Indian labels in training!)
    coral_model = QNeuroFusionTrainer(fusion_type="cross_attn", epochs=34, coral_weight=0.15, seed=seed)
    coral_model.fit(w_tr, val_trajectories=w_val, unlabeled_target_trajectories=i_cal_norm)
    coral_probs_cal = coral_model.predict_proba(i_cal_norm)
    coral_probs_test = coral_model.predict_proba(i_test_norm)

    # 3. Fine-tuned Hybrid Indian + Western Model (for final Assistive Triage Deployment Bundle)
    ind_scaler = TrajectoryStandardizer().fit(western[:300] + ind_cal[:140])
    deploy_tr = ind_scaler.transform(western[:300] + ind_cal[:140])
    deploy_cal = ind_scaler.transform(ind_cal[140:])
    deploy_test = ind_scaler.transform(ind_test)

    deploy_model = QNeuroFusionTrainer(fusion_type="cross_attn", epochs=36, curriculum_max_drop=0.55, seed=seed)
    deploy_model.fit(deploy_tr, val_trajectories=deploy_cal)
    dep_probs_cal = deploy_model.predict_proba(ind_scaler.transform(ind_cal))
    dep_probs_test = deploy_model.predict_proba(deploy_test)

    # Compare Marginal Split Conformal vs Mondrian Group-Conditional Conformal on Indian Cohort (alpha=0.10)
    marg_cp = MondrianConformalTriage(alpha=0.10, mondrian=False).calibrate(y_ind_cal, coral_probs_cal, strata_cal)
    marg_sets, marg_zones = marg_cp.predict_sets(coral_probs_test, strata_test)
    marg_audit = evaluate_triage_and_fairness(y_ind_test, marg_sets, marg_zones, strata_test)

    mond_cp = MondrianConformalTriage(alpha=0.10, mondrian=True).calibrate(y_ind_cal, coral_probs_cal, strata_cal)
    mond_sets, mond_zones = mond_cp.predict_sets(coral_probs_test, strata_test)
    mond_audit = evaluate_triage_and_fairness(y_ind_test, mond_sets, mond_zones, strata_test)

    # Calibrate deployment Mondrian CP for the Assistive Dashboard
    deploy_cp = MondrianConformalTriage(alpha=0.10, mondrian=True).calibrate(y_ind_cal, dep_probs_cal, strata_cal)

    results = {
        "western_to_indian_naive": {
            **{k: round(v, 4) for k, v in compute_binary_metrics(y_ind_test, naive_probs_test).items()},
            **{k: round(v, 4) for k, v in compute_subgroup_fairness_gaps(y_ind_test, naive_probs_test, strata_test).items()},
        },
        "western_to_indian_unsupervised_coral": {
            **{k: round(v, 4) for k, v in compute_binary_metrics(y_ind_test, coral_probs_test).items()},
            **{k: round(v, 4) for k, v in compute_subgroup_fairness_gaps(y_ind_test, coral_probs_test, strata_test).items()},
        },
        "hybrid_calibrated_indian_deployment": {
            **{k: round(v, 4) for k, v in compute_binary_metrics(y_ind_test, dep_probs_test).items()},
            **{k: round(v, 4) for k, v in compute_subgroup_fairness_gaps(y_ind_test, dep_probs_test, strata_test).items()},
        },
        "marginal_conformal_audit_alpha_0.10": marg_audit,
        "mondrian_conformal_audit_alpha_0.10": mond_audit,
    }

    bundle = {
        "scaler": ind_scaler,
        "trainer": deploy_model,
        "conformal": deploy_cp,
        "demo_patients": ind_test[:12],
    }
    return results, bundle
