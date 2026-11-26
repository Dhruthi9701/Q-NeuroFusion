"""Selective Triage Evaluation, Subgroup Coverage Auditing, & Cost-Saving Simulation."""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np


def evaluate_triage_and_fairness(
    y_true: Sequence[int] | np.ndarray,
    pred_sets: List[List[int]],
    zones: np.ndarray,
    strata: Sequence[str],
    cost_blood_panel_inr: float = 3500.0,
    cost_full_mri_workup_inr: float = 18000.0,
) -> Dict[str, object]:
    """Audit empirical coverage, subgroup coverage disparity, selective error, & triage cost."""
    yt = np.asarray(y_true, dtype=np.int64)
    st = np.asarray(strata)
    n = len(yt)

    covered = np.array([int(yt[i] in pred_sets[i]) for i in range(n)], dtype=np.float64)
    overall_cov = float(np.mean(covered))

    deferred_mask = zones == 2
    decided_mask = ~deferred_mask
    deferral_rate = float(np.mean(deferred_mask))

    if np.any(decided_mask):
        selective_preds = zones[decided_mask]
        selective_acc = float(np.mean(selective_preds == yt[decided_mask]))
        selective_error = 1.0 - selective_acc
    else:
        selective_acc = 1.0
        selective_error = 0.0

    subgroup_report: Dict[str, Dict[str, float]] = {}
    cov_list, def_list = [], []

    for grp in sorted(np.unique(st).tolist()):
        m = st == grp
        if np.sum(m) < 3:
            continue
        g_cov = float(np.mean(covered[m]))
        g_def = float(np.mean(deferred_mask[m]))
        cov_list.append(g_cov)
        def_list.append(g_def)
        subgroup_report[str(grp)] = {
            "n": int(np.sum(m)),
            "empirical_coverage": round(g_cov, 4),
            "deferral_rate": round(g_def, 4),
        }

    # Two-stage community triage cost simulation (per 1,000 screened older adults):
    # Universal MRI screening vs Selective Conformal Triage (Auto-Low: Rs 0 extra,
    # Deferred: order blood biomarker panel Rs 3,500, Auto-High: direct specialist MRI Rs 18,000)
    prop_low = float(np.mean(zones == 0))
    prop_high = float(np.mean(zones == 1))
    prop_def = deferral_rate

    universal_cost_per_patient = cost_full_mri_workup_inr
    staged_cost_per_patient = (
        prop_low * 0.0
        + prop_def * (cost_blood_panel_inr + 0.35 * cost_full_mri_workup_inr)
        + prop_high * cost_full_mri_workup_inr
    )
    cost_reduction_pct = 100.0 * (1.0 - staged_cost_per_patient / universal_cost_per_patient)

    return {
        "overall_coverage": round(overall_cov, 4),
        "worst_group_coverage": round(min(cov_list), 4) if cov_list else round(overall_cov, 4),
        "subgroup_coverage_gap": round(max(cov_list) - min(cov_list), 4) if len(cov_list) >= 2 else 0.0,
        "deferral_rate": round(deferral_rate, 4),
        "deferral_disparity": round(max(def_list) - min(def_list), 4) if len(def_list) >= 2 else 0.0,
        "selective_accuracy_non_deferred": round(selective_acc, 4),
        "selective_risk_non_deferred": round(selective_error, 4),
        "estimated_triage_cost_reduction_pct": round(cost_reduction_pct, 2),
        "subgroups": subgroup_report,
    }
