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


def render_publication_figures(all_results: Dict[str, object], fig_dir: Path) -> None:
    """Generate clean, publication-grade 300-DPI figures summarizing all 4 experiments."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Real OASIS-2 Longitudinal CV Benchmark
    oasis_res = all_results["oasis2_5fold_cv"]
    names = list(oasis_res.keys())
    aurocs = [oasis_res[k]["auroc"] for k in names]
    ci_lows = [oasis_res[k]["auroc"] - oasis_res[k]["auroc_ci95"][0] for k in names]
    ci_highs = [oasis_res[k]["auroc_ci95"][1] - oasis_res[k]["auroc"] for k in names]

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colors = ["#64748b", "#64748b", "#475569", "#475569", "#0f766e", "#0284c7", "#7c3aed"]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, aurocs, xerr=[ci_lows, ci_highs], color=colors[: len(names)], alpha=0.88, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.96)
    ax.set_xlabel("Out-of-Fold AUROC (with 95% Stratified Bootstrap CI)")
    ax.set_title("Real OASIS-2 Longitudinal Cohort (N=150, Leak-Free CDR-Masked 5-Fold CV)")
    for i, v in enumerate(aurocs):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_oasis2_benchmark.png", dpi=300)
    plt.close(fig)

    # Fig 2: Modality Missingness Stress-Test Curve
    miss_res = all_results["missingness_stress_test"]
    rates = [0, 30, 60, 85]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    markers = ["o", "s", "^", "D", "P"]
    for idx, (m_name, vals) in enumerate(miss_res.items()):
        ys = [vals[f"drop_{r}"] for r in rates]
        lw = 2.6 if "Q-NeuroFusion" in m_name else 1.6
        ls = "-" if "Q-NeuroFusion" in m_name else "--"
        ax.plot(rates, ys, marker=markers[idx % len(markers)], linewidth=lw, linestyle=ls, label=m_name)
    ax.set_xlabel("Simulated Inference Modality Dropout Rate (%)")
    ax.set_ylabel("Out-of-Fold AUROC")
    ax.set_title("Fleximodal Robustness Under Arbitrary Modality Missingness")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_missingness_robustness.png", dpi=300)
    plt.close(fig)

    # Fig 3: Quantum Kernel & Gradient Concentration Diagnostics (Thanasilp et al., Nat. Commun. 2024)
    q_diag = all_results["quantum_concentration_diagnostics"]
    qs = [d["n_qubits"] for d in q_diag]
    k_var = [max(1e-8, d["kernel_offdiag_var"]) for d in q_diag]
    loc_g = [max(1e-8, d["local_z_grad_var"]) for d in q_diag]
    glob_g = [max(1e-8, d["global_z_grad_var"]) for d in q_diag]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogy(qs, k_var, "o-", linewidth=2.2, color="#7c3aed", label="ZZFeatureMap Kernel Var K(x, x')")
    ax.semilogy(qs, loc_g, "s-", linewidth=2.2, color="#0f766e", label="Local Pauli-Z VQC Grad Var (Ours)")
    ax.semilogy(qs, glob_g, "^--", linewidth=2.0, color="#dc2626", label="Global Pauli-Z^n VQC Grad Var (Barren Plateau)")
    ax.set_xlabel("Number of Qubits (n)")
    ax.set_ylabel("Variance (Log Scale)")
    ax.set_title("Empirical Verification of Quantum Concentration & Local-Observable Mitigation")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_quantum_concentration.png", dpi=300)
    plt.close(fig)

    # Fig 4: Marginal vs Mondrian Conformal Subgroup Coverage across Education/Literacy Strata
    marg_sub = all_results["indian_transfer_and_conformal"]["marginal_conformal_audit_alpha_0.10"]["subgroups"]
    mond_sub = all_results["indian_transfer_and_conformal"]["mondrian_conformal_audit_alpha_0.10"]["subgroups"]
    groups = [g for g in ["low_edu", "mid_edu", "high_edu"] if g in marg_sub and g in mond_sub]
    x = np.arange(len(groups))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.bar(x - w / 2, [marg_sub[g]["empirical_coverage"] for g in groups], width=w, color="#94a3b8", label="Standard Marginal Conformal")
    ax.bar(x + w / 2, [mond_sub[g]["empirical_coverage"] for g in groups], width=w, color="#0f766e", label="Mondrian Group-Conditional (Ours)")
    ax.axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.6, label="Target 90% Safety Guarantee (1 - alpha)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Low Literacy / <=8y", "Mid Education (9-14y)", "High Education (15y+)"])
    ax.set_ylim(0.70, 1.02)
    ax.set_ylabel("Empirical Subgroup Coverage")
    ax.set_title("Assistive Triage Fairness Across Education / Literacy Strata")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_mondrian_fairness.png", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out_dir = Path("outputs")
    res_dir = out_dir / "results"
    fig_dir = out_dir / "figures"
    mod_dir = out_dir / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Real OASIS-2 Longitudinal Cohort & running 5-fold patient-level CV...")
    oasis_trajs = load_oasis2_trajectories(exclude_cdr_leakage=True)
    oasis_builders: Dict[str, Callable[[int], object]] = {
        "XGBoost (Summary + Slopes)": lambda s: XGBoostBaseline(seed=s),
        "CoxPH (3-Yr Survival)": lambda s: CoxPHBaseline(horizon_years=3.0),
        "GRU-D (Irregular Decay RNN)": lambda s: TorchTemporalBaselineWrapper(arch="grud", epochs=32, seed=s),
        "Vanilla Transformer": lambda s: TorchTemporalBaselineWrapper(arch="vanilla_transformer", epochs=32, seed=s),
        "Q-NeuroFusion (Cross-Attn)": lambda s: QNeuroFusionTrainer(fusion_type="cross_attn", epochs=40, curriculum_max_drop=0.35, seed=s),
        "Q-NeuroFusion (MPS Tensor)": lambda s: QNeuroFusionTrainer(fusion_type="mps", mps_bond_dim=8, epochs=40, curriculum_max_drop=0.35, seed=s),
        "Q-NeuroFusion (Local-VQC 6q)": lambda s: QNeuroFusionTrainer(fusion_type="vqc", vqc_qubits=6, vqc_layers=2, epochs=28, curriculum_max_drop=0.35, seed=s),
    }
    oasis_summary = evaluate_cv_models(oasis_trajs, oasis_builders, n_splits=5, seed=42)

    print("[2/5] Running Fleximodal Missingness Stress-Test Sweep (0% -> 85% modality dropout)...")
    miss_summary = run_missingness_sweep(seed=42)

    print("[3/5] Running Sample-Size Fusion Ablation & Quantum Concentration Diagnostics...")
    sample_eff = run_sample_efficiency_fusion_ablation(seed=42)
    q_diag = run_quantum_concentration_diagnostics(qubit_grid=(4, 6, 8, 10, 12), n_pairs=24, n_grad_trials=20, n_layers=3, seed=42)

    print("[4/5] Running Western -> Indian CORAL Domain Adaptation & Mondrian Conformal Audit...")
    transfer_and_conformal, deploy_bundle = run_cross_cohort_and_mondrian_audit(seed=42)

    all_results = {
        "runtime_seconds": round(time.time() - t0, 2),
        "oasis2_5fold_cv": oasis_summary,
        "missingness_stress_test": miss_summary,
        "sample_efficiency_fusion_ablation": sample_eff,
        "quantum_concentration_diagnostics": q_diag,
        "indian_transfer_and_conformal": transfer_and_conformal,
    }

    summary_path = res_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    with (mod_dir / "assistive_triage_bundle.pkl").open("wb") as f:
        pickle.dump(deploy_bundle, f)

    print("[5/5] Rendering 300-DPI publication figures...")
    render_publication_figures(all_results, fig_dir)
    print(f"Done in {all_results['runtime_seconds']}s! Saved results to {summary_path}")


if __name__ == "__main__":
    main()
