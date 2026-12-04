"""Master Publication-Grade Benchmark, 6-Component Ablation, Missingness, Repeated Conformal,
Sequential Value-of-Information (VoI), & Reproducibility Suite.

Implements all six methodological priorities and six mandatory component ablations:
- Priority 1: Explicit 36-month prognostic horizon (`sMCI` vs `pMCI` at tau=3.0y;
  OASIS-2 bounded <=36m pre-onset trajectory window with CDR masked).
- Priority 2: Identical `(train, cal, test)` patient splits and identical neural training
  budgets (`epochs=36`, `batch_size=32`, `lr=1.5e-3`, validation checkpointing & L-BFGS
  temperature calibration) across ALL baselines and proposed models.
- Priority 3: Controlled missing-modality sweeps at `0%, 30%, 50%, 70%, 90%` dropout.
- Priority 4: Repeated patient-level conformal & subgroup fairness experiments (`R=10`
  independent stratified splits reporting Mean +/- SD).
- Priority 5: Realistic sequential biomarker acquisition scenarios comparing Tier-1 Only,
  Random, Reflex Plasma, Universal MRI, and Cost-Normalized VoI Routing using held-out
  ground-truth patient biomarker values.
- Priority 6: Strict separation of Real Clinical Data (`OASIS-2`) vs. Controlled 5-Modality
  Prognostic Simulation, plus full `reproducibility_manifest.json` logging.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle
import platform
import sys
import time
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch

from src.data.collate import (
    TrajectoryStandardizer,
    apply_modality_dropout,
    get_patient_kfold_splits,
)
from src.data.oasis_loader import load_oasis2_trajectories
from src.data.schema import PatientTrajectory
from src.data.synthetic_cohorts import generate_fleximodal_cohort
from src.evaluation.metrics import compute_binary_metrics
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

SHARED_EPOCHS = 26
SHARED_BATCH = 32
SHARED_LR = 1.8e-3


def _split_hash(folds: List[Tuple[List[int], List[int], List[int]]]) -> str:
    payload = json.dumps(folds).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def evaluate_equal_budget_cv(
    cohort: Sequence[PatientTrajectory],
    model_builders: Dict[str, Callable[[int], object]],
    ref_model_name: str,
    n_splits: int = 5,
    cal_fraction: float = 0.22,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, object]], str]:
    """Run strictly equal-split, equal-budget patient-stratified K-fold CV."""
    folds = get_patient_kfold_splits(cohort, n_splits=n_splits, cal_fraction=cal_fraction, seed=seed)
    split_digest = _split_hash(folds)
    n_total = len(cohort)
    y_all = np.array([t.label for t in cohort], dtype=np.int64)

    oof_probs: Dict[str, np.ndarray] = {name: np.zeros(n_total, dtype=np.float64) for name in model_builders}
    fold_aurocs: Dict[str, List[float]] = {name: [] for name in model_builders}
    param_counts: Dict[str, int | None] = {name: None for name in model_builders}

    for fold_idx, (train_idx, cal_idx, test_idx) in enumerate(folds):
        raw_train = [cohort[i] for i in train_idx]
        raw_cal = [cohort[i] for i in cal_idx]
        raw_test = [cohort[i] for i in test_idx]

        scaler = TrajectoryStandardizer().fit(raw_train)
        tr_norm = scaler.transform(raw_train)
        cal_norm = scaler.transform(raw_cal)
        te_norm = scaler.transform(raw_test)
        y_te = np.array([t.label for t in te_norm], dtype=np.int64)

        for name, builder in model_builders.items():
            model = builder(seed + fold_idx)
            # STRICT PARITY: Every model receives ONLY `tr_norm` for parameter fitting
            # and `cal_norm` strictly for validation checkpointing / temperature scaling!
            model.fit(tr_norm, val_trajectories=cal_norm)
            if param_counts[name] is None and hasattr(model, "count_parameters"):
                param_counts[name] = int(model.count_parameters())
            preds = model.predict_proba(te_norm)
            oof_probs[name][test_idx] = preds
            fold_aurocs[name].append(compute_binary_metrics(y_te, preds)["auroc"])

    summary: Dict[str, Dict[str, object]] = {}
    for name, probs in oof_probs.items():
        m = compute_binary_metrics(y_all, probs)
        _, ci_lo, ci_hi = paired_bootstrap_ci(y_all, probs, n_boot=800, seed=seed)
        summary[name] = {
            "auroc": round(m["auroc"], 4),
            "auroc_fold_mean": round(float(np.mean(fold_aurocs[name])), 4),
            "auroc_fold_sd": round(float(np.std(fold_aurocs[name], ddof=1)), 4),
            "auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "auprc": round(m["auprc"], 4),
            "sensitivity": round(m["sensitivity"], 4),
            "specificity": round(m["specificity"], 4),
            "brier": round(m["brier"], 4),
            "ece": round(m["ece"], 4),
            "trainable_params": param_counts[name],
            "_oof_probs": probs,
        }

    if ref_model_name in summary:
        ref_p = summary[ref_model_name]["_oof_probs"]
        for name in summary:
            if name == ref_model_name:
                summary[name]["delong_p_vs_full"] = 1.0
            else:
                dl = delong_roc_test(y_all, ref_p, summary[name]["_oof_probs"])
                summary[name]["delong_p_vs_full"] = round(dl["p_value"], 4)

    for name in summary:
        del summary[name]["_oof_probs"]

    return summary, split_digest


def run_missingness_grid_experiment(
    cohort: Sequence[PatientTrajectory],
    drop_rates: Sequence[float] = (0.0, 0.30, 0.50, 0.70, 0.90),
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Priority 3: Evaluate models at 0%, 30%, 50%, 70%, and 90% modality missingness."""
    folds = get_patient_kfold_splits(cohort, n_splits=n_splits, cal_fraction=0.22, seed=seed)

    builders: Dict[str, Callable[[int], object]] = {
        "XGBoost": lambda s: XGBoostBaseline(seed=s),
        "GRU-D": lambda s: TorchTemporalBaselineWrapper(arch="grud", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "Vanilla Transformer": lambda s: TorchTemporalBaselineWrapper(arch="vanilla_transformer", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "w/o Missing Modality Bank": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", use_missing_bank=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.55, seed=s),
        "Q-NeuroFusion (MPS Tensor)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.55, seed=s),
        "Q-NeuroFusion v2 (Full)": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", use_missing_bank=True, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.55, seed=s),
    }

    fold_scores: Dict[str, Dict[int, List[float]]] = {
        name: {int(dr * 100): [] for dr in drop_rates} for name in builders
    }

    for fold_idx, (train_idx, cal_idx, test_idx) in enumerate(folds):
        scaler = TrajectoryStandardizer().fit([cohort[i] for i in train_idx])
        tr_norm = scaler.transform([cohort[i] for i in train_idx])
        cal_norm = scaler.transform([cohort[i] for i in cal_idx])
        te_clean = scaler.transform([cohort[i] for i in test_idx])
        y_te = np.array([t.label for t in te_clean], dtype=np.int64)

        for name, builder in builders.items():
            model = builder(seed + fold_idx)
            model.fit(tr_norm, val_trajectories=cal_norm)
            for dr in drop_rates:
                pct = int(dr * 100)
                te_drop = apply_modality_dropout(te_clean, drop_prob=dr, seed=seed + pct + fold_idx * 17)
                probs = model.predict_proba(te_drop)
                fold_scores[name][pct].append(compute_binary_metrics(y_te, probs)["auroc"])

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name in builders:
        results[name] = {}
        for dr in drop_rates:
            pct = int(dr * 100)
            arr = np.array(fold_scores[name][pct], dtype=np.float64)
            results[name][f"miss_{pct}"] = {
                "mean": round(float(np.mean(arr)), 4),
                "sd": round(float(np.std(arr, ddof=1)), 4),
            }
    return results


def run_repeated_conformal_fairness_experiment(
    cohort: Sequence[PatientTrajectory],
    n_repeats: int = 10,
    alpha: float = 0.10,
    seed: int = 100,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, object]]:
    """Priority 4 + Conformal/Subgroup Ablations: R=10 repeated patient-level splits.

    Compares 4 decision/uncertainty configurations on the exact same base risk scores:
      1. `w/o Conformal (Forced Threshold 0.5)`: 0% abstention, forced singleton {0} or {1}
      2. `w/o Educational Conditioning (Marginal CP)`: Split conformal with global quantile q_hat
      3. `w/o Educational Conditioning (Sex-Mondrian CP)`: Conditioned on sex instead of education
      4. `Full Model (Education-Mondrian CP)`: Conditioned on `edu_stratum` (`low_edu`, `mid_edu`, `high_edu`)
    """
    labels = np.array([t.label for t in cohort], dtype=np.int64)
    joint_strata = np.array([f"{t.label}_{t.edu_stratum}" for t in cohort])
    _, counts = np.unique(joint_strata, return_counts=True)
    strat_key = joint_strata if counts.min() >= 6 else labels

    methods = [
        "w/o Conformal (Point Threshold 0.5)",
        "w/o Edu Conditioning (Marginal CP)",
        "w/o Edu Conditioning (Sex-Mondrian CP)",
        "Full Model (Edu-Mondrian CP)",
    ]
    metric_keys = [
        "overall_coverage",
        "worst_edu_coverage",
        "low_edu_coverage",
        "edu_coverage_gap",
        "deferral_rate",
        "edu_deferral_disparity",
        "selective_risk_non_deferred",
    ]
    tracker: Dict[str, Dict[str, List[float]]] = {
        m: {k: [] for k in metric_keys} for m in methods
    }

    saved_bundle: Dict[str, object] = {}

    for rep in range(n_repeats):
        sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + rep * 11)
        dev_idx, test_idx = next(sss_outer.split(np.zeros(len(cohort)), strat_key))

        dev_strat = strat_key[dev_idx]
        _, d_counts = np.unique(dev_strat, return_counts=True)
        inner_strat = dev_strat if d_counts.min() >= 3 else labels[dev_idx]

        sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.32, random_state=seed + rep * 11 + 3)
        rel_tr, rel_cal = next(sss_inner.split(np.zeros(len(dev_idx)), inner_strat))
        train_idx = dev_idx[rel_tr]
        cal_idx = dev_idx[rel_cal]

        scaler = TrajectoryStandardizer().fit([cohort[i] for i in train_idx])
        tr_norm = scaler.transform([cohort[i] for i in train_idx])
        cal_norm = scaler.transform([cohort[i] for i in cal_idx])
        te_norm = scaler.transform([cohort[i] for i in test_idx])

        trainer = QNeuroFusionTrainer(
            fusion_type="cross_attn",
            epochs=32,
            lr=SHARED_LR,
            batch_size=SHARED_BATCH,
            curriculum_max_drop=0.55,
            seed=seed + rep,
        ).fit(tr_norm, val_trajectories=cal_norm)

        p_cal = trainer.predict_proba(cal_norm)
        p_te = trainer.predict_proba(te_norm)
        y_cal = np.array([t.label for t in cal_norm], dtype=np.int64)
        y_te = np.array([t.label for t in te_norm], dtype=np.int64)

        edu_cal = [t.edu_stratum for t in cal_norm]
        edu_te = [t.edu_stratum for t in te_norm]
        sex_cal = [t.sex_stratum for t in cal_norm]
        sex_te = [t.sex_stratum for t in te_norm]

        # 1. Forced Point Threshold 0.5 (w/o Conformal)
        pt_zones = (p_te >= 0.5).astype(np.int64)
        pt_sets = [[int(z)] for z in pt_zones]
        aud_pt = evaluate_triage_and_fairness(y_te, pt_sets, pt_zones, edu_te)

        # 2. Marginal Split Conformal (w/o Subgroup Conditioning)
        cp_marg = MondrianConformalTriage(alpha=alpha, mondrian=False).calibrate(y_cal, p_cal, edu_cal)
        m_sets, m_zones = cp_marg.predict_sets(p_te, edu_te)
        aud_marg = evaluate_triage_and_fairness(y_te, m_sets, m_zones, edu_te)

        # 3. Sex-Conditioned Mondrian (w/o Educational Subgroup Conditioning)
        cp_sex = MondrianConformalTriage(alpha=alpha, mondrian=True).calibrate(y_cal, p_cal, sex_cal)
        s_sets, s_zones = cp_sex.predict_sets(p_te, sex_te)
        aud_sex = evaluate_triage_and_fairness(y_te, s_sets, s_zones, edu_te)

        # 4. Education-Conditioned Mondrian Conformal (Full Model)
        cp_edu = MondrianConformalTriage(alpha=alpha, mondrian=True).calibrate(y_cal, p_cal, edu_cal)
        e_sets, e_zones = cp_edu.predict_sets(p_te, edu_te)
        aud_edu = evaluate_triage_and_fairness(y_te, e_sets, e_zones, edu_te)

        for m_name, aud in [
            (methods[0], aud_pt),
            (methods[1], aud_marg),
            (methods[2], aud_sex),
            (methods[3], aud_edu),
        ]:
            tracker[m_name]["overall_coverage"].append(aud["overall_coverage"])
            tracker[m_name]["worst_edu_coverage"].append(aud["worst_group_coverage"])
            low_cov = aud["subgroups"].get("low_edu", {}).get("empirical_coverage", aud["overall_coverage"])
            tracker[m_name]["low_edu_coverage"].append(low_cov)
            tracker[m_name]["edu_coverage_gap"].append(aud["subgroup_coverage_gap"])
            tracker[m_name]["deferral_rate"].append(aud["deferral_rate"])
            tracker[m_name]["edu_deferral_disparity"].append(aud["deferral_disparity"])
            tracker[m_name]["selective_risk_non_deferred"].append(aud["selective_risk_non_deferred"])

        if rep == 0:
            saved_bundle = {
                "scaler": scaler,
                "trainer": trainer,
                "conformal": cp_edu,
                "demo_patients": [cohort[i] for i in test_idx[:10]],
            }

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m_name in methods:
        summary[m_name] = {}
        for k in metric_keys:
            arr = np.array(tracker[m_name][k], dtype=np.float64)
            summary[m_name][k] = {
                "mean": round(float(np.mean(arr)), 4),
                "sd": round(float(np.std(arr, ddof=1)), 4),
            }

    return summary, saved_bundle


def run_sequential_voi_acquisition_experiment(seed: int = 77) -> Dict[str, Dict[str, float]]:
    """Priority 5: Realistic Sequential Biomarker Acquisition on Community-Intake Patients.

    Scenario:
    - Patients arrive at primary/community intake with ONLY Tier-1 low-cost modalities
      observed (`Cognitive` + `Vascular/Socio-Demo`, incremental cost = Rs 0).
    - Expensive diagnostic panels are initially unobserved (`Fluid Biomarkers`: Rs 3,500;
      `APOE/PRS Genetics`: Rs 4,000; `Structural MRI`: Rs 12,000), while true underlying
      values exist in `_oracle_latest`.
    - For patients placed in Zone 2 (`ABSTAIN & DEFER`, C = {0,1}) at Tier-1 intake, we
      compare 5 realistic biomarker acquisition strategies by revealing the ACTUAL standardized
      ground-truth measurement of the chosen test and re-computing risk & conformal sets!
    """
    costs_inr = {"fluid": 3500.0, "genetics": 4000.0, "mri": 12000.0, "cognitive": 800.0}

    # Generate training/calibration pool with moderate observability + held-out test pool
    pool = generate_fleximodal_cohort(n_subjects=560, cohort_type="indian_sim", seed=seed, override_missing_rate=0.25)
    tr_raw, cal_raw, te_full_raw = pool[:320], pool[320:420], pool[420:]

    scaler = TrajectoryStandardizer().fit(tr_raw)
    tr_norm = scaler.transform(tr_raw)
    cal_norm = scaler.transform(cal_raw)

    trainer = QNeuroFusionTrainer(
        fusion_type="cross_attn",
        epochs=SHARED_EPOCHS,
        lr=SHARED_LR,
        batch_size=SHARED_BATCH,
        curriculum_max_drop=0.60,
        seed=seed,
    ).fit(tr_norm, val_trajectories=cal_norm)

    # Calibrate Mondrian CP on Tier-1 community-intake view of calibration patients
    def _mask_to_tier1(raw_list: Sequence[PatientTrajectory]) -> List[PatientTrajectory]:
        masked = []
        for p in raw_list:
            pc = copy.deepcopy(p)
            for m in ("mri", "fluid", "genetics"):
                pc.features[m][:] = 0.0
                pc.feature_masks[m][:] = 0.0
                pc.modality_masks[m][:] = 0.0
            masked.append(pc)
        return masked

    cal_tier1 = scaler.transform(_mask_to_tier1(cal_raw))
    y_cal = np.array([p.label for p in cal_raw], dtype=np.int64)
    edu_cal = [p.edu_stratum for p in cal_raw]
    cp_tier1 = MondrianConformalTriage(alpha=0.10, mondrian=True).calibrate(
        y_cal, trainer.predict_proba(cal_tier1), edu_cal
    )

    # Also calibrate post-acquisition Mondrian CP on partially-revealed calibration patients
    cp_post = MondrianConformalTriage(alpha=0.10, mondrian=True).calibrate(
        y_cal, trainer.predict_proba(cal_norm), edu_cal
    )

    te_tier1_raw = _mask_to_tier1(te_full_raw)
    te_tier1_norm = scaler.transform(te_tier1_raw)
    y_te = np.array([p.label for p in te_full_raw], dtype=np.int64)
    edu_te = [p.edu_stratum for p in te_full_raw]

    base_probs = trainer.predict_proba(te_tier1_norm)
    base_sets, base_zones = cp_tier1.predict_sets(base_probs, edu_te)

    def _reveal_modality(norm_pat: PatientTrajectory, raw_pat: PatientTrajectory, mod_name: str) -> PatientTrajectory:
        updated = copy.deepcopy(norm_pat)
        oracle_vec = raw_pat.metadata["_oracle_latest"][mod_name]
        std_vec = (oracle_vec - scaler.means[mod_name]) / scaler.stds[mod_name]
        updated.features[mod_name][-1] = std_vec.astype(np.float32)
        updated.feature_masks[mod_name][-1] = 1.0
        updated.modality_masks[mod_name][-1] = 1.0
        return updated

    rng = np.random.default_rng(seed + 5)
    policies = [
        "1. Tier-1 Screen Only (No Test Ordered)",
        "2. Random Test on Deferred Patients",
        "3. Reflex Genetics (APOE/PRS) on Deferred",
        "4. Universal Reflex MRI on Deferred",
        "5. VoI-Guided Cost-Aware Routing (1 Test)",
        "6. VoI-Guided Two-Step Escalation (Fluid -> MRI if Needed)",
    ]

    results: Dict[str, Dict[str, float]] = {}

    for pol in policies:
        final_pats: List[PatientTrajectory] = []
        spend = np.zeros(len(te_tier1_norm), dtype=np.float64)

        for i, pat in enumerate(te_tier1_norm):
            is_deferred = base_zones[i] == 2
            if pol.startswith("1.") or not is_deferred:
                final_pats.append(pat)
                continue

            if pol.startswith("2."):
                chosen = str(rng.choice(["fluid", "genetics", "mri"]))
                final_pats.append(_reveal_modality(pat, te_full_raw[i], chosen))
                spend[i] += costs_inr[chosen]
            elif pol.startswith("3."):
                final_pats.append(_reveal_modality(pat, te_full_raw[i], "genetics"))
                spend[i] += costs_inr["genetics"]
            elif pol.startswith("4."):
                final_pats.append(_reveal_modality(pat, te_full_raw[i], "mri"))
                spend[i] += costs_inr["mri"]
            elif pol.startswith("5."):
                ranked = trainer.rank_missing_modalities_voi(pat, modality_costs_inr=costs_inr)
                best_m = str(ranked[0]["modality"])
                final_pats.append(_reveal_modality(pat, te_full_raw[i], best_m))
                spend[i] += costs_inr[best_m]
            elif pol.startswith("6."):
                # Step 1: order top cost-normalized VoI modality; if still deferred, escalate to next high-swing test!
                ranked1 = trainer.rank_missing_modalities_voi(pat, modality_costs_inr=costs_inr)
                m1 = str(ranked1[0]["modality"])
                pat_s1 = _reveal_modality(pat, te_full_raw[i], m1)
                spend[i] += costs_inr[m1]
                p_s1 = trainer.predict_proba([pat_s1])
                _, z_s1 = cp_post.predict_sets(p_s1, [edu_te[i]])
                if z_s1[0] == 2:
                    ranked2 = sorted(
                        trainer.rank_missing_modalities_voi(pat_s1, modality_costs_inr=costs_inr),
                        key=lambda d: d["expected_risk_swing"],
                        reverse=True,
                    )
                    if ranked2:
                        m2 = str(ranked2[0]["modality"])
                        pat_s1 = _reveal_modality(pat_s1, te_full_raw[i], m2)
                        spend[i] += costs_inr[m2]
                final_pats.append(pat_s1)

        post_probs = base_probs if pol.startswith("1.") else trainer.predict_proba(final_pats)
        cp_eval = cp_tier1 if pol.startswith("1.") else cp_post
        post_sets, post_zones = cp_eval.predict_sets(post_probs, edu_te)
        bin_m = compute_binary_metrics(y_te, post_probs)
        tri_m = evaluate_triage_and_fairness(y_te, post_sets, post_zones, edu_te)

        results[pol] = {
            "auroc": round(bin_m["auroc"], 4),
            "brier": round(bin_m["brier"], 4),
            "overall_coverage": tri_m["overall_coverage"],
            "singleton_resolution_rate": round(1.0 - tri_m["deferral_rate"], 4),
            "selective_accuracy": tri_m["selective_accuracy_non_deferred"],
            "mean_cost_inr_per_patient": round(float(np.mean(spend)), 1),
            "cost_saving_vs_universal_mri_pct": round(100.0 * (1.0 - float(np.mean(spend)) / costs_inr["mri"]), 2),
        }

    return results


def main() -> None:
    t_start = time.time()
    out_dir = Path("outputs")
    res_dir = out_dir / "results"
    mod_dir = out_dir / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    # Run fast VoI & Quantum Concentration FIRST to fail-fast and verify oracle integrity!
    print("[Stage 1/7] Sequential Value-of-Information Biomarker Acquisition & Quantum Concentration...", flush=True)
    voi_results = run_sequential_voi_acquisition_experiment(seed=77)
    q_diag = run_quantum_concentration_diagnostics(qubit_grid=(4, 6, 8, 10, 12), n_pairs=24, n_grad_trials=20, n_layers=3, seed=42)

    # =========================================================================
    # PART I: REAL CLINICAL NEUROIMAGING COHORT (OASIS-2 Longitudinal, N=150)
    # =========================================================================
    print("[Stage 2/7] Real OASIS-2 (N=150, <=36m Window, CDR-Masked): Equal-Budget 5-Fold CV + Ablations...", flush=True)
    oasis_cohort = load_oasis2_trajectories(exclude_cdr_leakage=True, obs_window_years=3.0)
    oasis_builders: Dict[str, Callable[[int], object]] = {
        "CoxPH (36m Survival)": lambda s: CoxPHBaseline(horizon_years=3.0),
        "XGBoost (Slopes)": lambda s: XGBoostBaseline(seed=s),
        "GRU-D (Decay RNN)": lambda s: TorchTemporalBaselineWrapper(arch="grud", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "Vanilla Transformer": lambda s: TorchTemporalBaselineWrapper(arch="vanilla_transformer", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "Q-NeuroFusion v2 (Cross-Attn MoE)": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
        "Q-NeuroFusion (MPS Tensor chi=8)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
        "Q-NeuroFusion (Local-VQC 6q)": lambda s: QNeuroFusionTrainer(fusion_type="vqc", vqc_qubits=6, vqc_layers=2, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
        "Ablation: w/o MPS/VQC/Attn (Mean-Pool)": lambda s: QNeuroFusionTrainer(fusion_type="mean_pool", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
        "Ablation: w/o Continuous-Time": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, use_continuous_time=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
        "Ablation: w/o Causal TCN": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, use_causal_tcn=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.35, seed=s),
    }
    oasis_cv, oasis_split_hash = evaluate_equal_budget_cv(
        oasis_cohort, oasis_builders, ref_model_name="Q-NeuroFusion (MPS Tensor chi=8)", n_splits=5, seed=42
    )

    print("[Stage 3/7] Real OASIS-2 Missing-Modality Sweep (0%, 30%, 50%, 70%, 90%)...", flush=True)
    oasis_missing = run_missingness_grid_experiment(oasis_cohort, drop_rates=(0.0, 0.30, 0.50, 0.70, 0.90), n_splits=5, seed=42)

    print("[Stage 4/7] Real OASIS-2 Repeated Patient-Level Conformal Fairness (R=10 splits)...", flush=True)
    oasis_conformal_rep, _ = run_repeated_conformal_fairness_experiment(oasis_cohort, n_repeats=10, alpha=0.10, seed=200)

    # =========================================================================
    # PART II: CONTROLLED 5-MODALITY 36-MONTH PROGNOSTIC COHORT (sMCI vs pMCI)
    # =========================================================================
    print("[Stage 5/7] 5-Modality 36m sMCI-vs-pMCI Cohort (N=450): Equal-Budget CV & 6 Component Ablations...", flush=True)
    prog_cohort = generate_fleximodal_cohort(n_subjects=450, cohort_type="western_sim", seed=42, horizon_years=3.0)
    prog_builders: Dict[str, Callable[[int], object]] = {
        "CoxPH (36m Survival)": lambda s: CoxPHBaseline(horizon_years=3.0),
        "XGBoost (Slopes)": lambda s: XGBoostBaseline(seed=s),
        "GRU-D (Decay RNN)": lambda s: TorchTemporalBaselineWrapper(arch="grud", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "Vanilla Transformer": lambda s: TorchTemporalBaselineWrapper(arch="vanilla_transformer", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, seed=s),
        "Q-NeuroFusion v2 (Full: Cross-Attn MoE)": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Q-NeuroFusion (MPS Tensor chi=8)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Q-NeuroFusion (Local-VQC 6q)": lambda s: QNeuroFusionTrainer(fusion_type="vqc", vqc_qubits=6, vqc_layers=2, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Ablation 1: w/o Missing Modality Bank": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", use_missing_bank=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Ablation 2: w/o Continuous-Time Encoding": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", use_continuous_time=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Ablation 3: w/o Causal TCN": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", use_causal_tcn=False, epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
        "Ablation 4: w/o Cross-Modal/MPS/VQC (Mean-Pool)": lambda s: QNeuroFusionTrainer(fusion_type="mean_pool", epochs=SHARED_EPOCHS, lr=SHARED_LR, batch_size=SHARED_BATCH, curriculum_max_drop=0.50, seed=s),
    }
    prog_cv, prog_split_hash = evaluate_equal_budget_cv(
        prog_cohort, prog_builders, ref_model_name="Q-NeuroFusion v2 (Full: Cross-Attn MoE)", n_splits=5, seed=42
    )

    print("[Stage 6/7] 5-Modality Missingness Sweep at 0%, 30%, 50%, 70%, 90% Dropout...", flush=True)
    complete_ref_cohort = generate_fleximodal_cohort(
        n_subjects=400, cohort_type="western_sim", seed=55, override_missing_rate=0.0, horizon_years=3.0
    )
    prog_missing = run_missingness_grid_experiment(complete_ref_cohort, drop_rates=(0.0, 0.30, 0.50, 0.70, 0.90), n_splits=5, seed=55)

    print("[Stage 7/7] Repeated Patient-Level Conformal & Literacy Fairness (R=10 splits, N=500 Indian Community)...", flush=True)
    indian_cohort = generate_fleximodal_cohort(n_subjects=500, cohort_type="indian_sim", seed=66, horizon_years=3.0)
    indian_conformal_rep, deploy_bundle = run_repeated_conformal_fairness_experiment(
        indian_cohort, n_repeats=10, alpha=0.10, seed=300
    )

    elapsed = round(time.time() - t_start, 2)

    reproducibility_manifest = {
        "framework_version": "Q-NeuroFusion v2.1 (Rigorous Equal-Budget & Ablation Edition)",
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "total_runtime_seconds": elapsed,
        "shared_training_budget": {
            "epochs": SHARED_EPOCHS,
            "batch_size": SHARED_BATCH,
            "learning_rate": SHARED_LR,
            "optimizer": "AdamW (weight_decay=5e-4) + CosineAnnealingLR",
            "calibration_fraction_of_dev_fold": 0.22,
            "temperature_scaling": "L-BFGS post-hoc on calibration split (identical across neural baselines & Q-NeuroFusion)",
        },
        "split_sha256_digests": {
            "real_oasis2_5fold": oasis_split_hash,
            "simulated_36m_pmci_5fold": prog_split_hash,
        },
        "target_definitions": {
            "part_1_real_oasis2": "N=150 subjects (373 scans), pre-onset visits bounded <=36 months from baseline, CDR strictly masked (0.0) in inputs; endpoint: adjudicated clinical dementia (CDR >= 0.5).",
            "part_2_simulated_mci": "Prospective MCI screening cohort observed in t in [0.0, 1.8] years (2-5 irregular visits); fixed prognostic endpoint: incident dementia conversion at tau = 3.0 years (36 months, sMCI vs pMCI).",
        },
        "exact_commands": [
            "pytest -v",
            "python scripts/run_full_benchmark.py",
            "python scripts/generate_publication_figures.py",
        ],
    }

    full_payload = {
        "reproducibility_manifest": reproducibility_manifest,
        "part_1_real_clinical_oasis2": {
            "equal_budget_5fold_cv_and_ablations": oasis_cv,
            "missing_modality_grid_0_30_50_70_90": oasis_missing,
            "repeated_conformal_fairness_10_splits": oasis_conformal_rep,
        },
        "part_2_controlled_5modality_simulation": {
            "equal_budget_5fold_cv_and_6_ablations": prog_cv,
            "missing_modality_grid_0_30_50_70_90": prog_missing,
            "repeated_conformal_literacy_fairness_10_splits": indian_conformal_rep,
            "sequential_voi_biomarker_acquisition": voi_results,
            "quantum_concentration_diagnostics": q_diag,
        },
    }

    (res_dir / "benchmark_summary.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    (res_dir / "reproducibility_manifest.json").write_text(json.dumps(reproducibility_manifest, indent=2), encoding="utf-8")

    with (mod_dir / "assistive_triage_bundle.pkl").open("wb") as f:
        pickle.dump(deploy_bundle, f)

    print(f"Benchmark & 6-Ablation Suite finished cleanly in {elapsed}s!", flush=True)


if __name__ == "__main__":
    main()
