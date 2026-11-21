"""Non-parametric DeLong AUROC test and paired bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def _structural_components(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong structural components V10 and V01."""
    m = len(pos_scores)
    n = len(neg_scores)
    # Pairwise comparison matrix: (m, n)
    diff = pos_scores[:, None] - neg_scores[None, :]
    mat = np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))
    auc = float(np.mean(mat))
    v10 = np.mean(mat, axis=1)  # (m,)
    v01 = np.mean(mat, axis=0)  # (n,)
    return auc, v10, v01


def delong_roc_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
) -> Dict[str, float]:
    """Two-sided paired DeLong test for difference between two correlated AUROCs."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(y_prob_a, dtype=np.float64)
    pb = np.asarray(y_prob_b, dtype=np.float64)

    pos_mask = yt == 1
    neg_mask = yt == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "delta_auc": 0.0, "z_stat": 0.0, "p_value": 1.0}

    auc_a, v10_a, v01_a = _structural_components(pa[pos_mask], pa[neg_mask])
    auc_b, v10_b, v01_b = _structural_components(pb[pos_mask], pb[neg_mask])

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov = s10 / m + s01 / n

    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    delta = auc_a - auc_b
    if var_diff <= 1e-12:
        return {"auc_a": auc_a, "auc_b": auc_b, "delta_auc": delta, "z_stat": 0.0, "p_value": 1.0}

    z_stat = delta / np.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta_auc": float(delta),
        "z_stat": float(z_stat),
        "p_value": p_val,
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return `(point_auroc, ci_low_95, ci_high_95)` via stratified bootstrap."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    point = float(roc_auc_score(yt, yp))
    rng = np.random.default_rng(seed)

    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    boots = []
    for _ in range(n_boot):
        sp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([sp, sn])
        boots.append(float(roc_auc_score(yt[idx], yp[idx])))

    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)
