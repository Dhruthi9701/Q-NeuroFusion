"""Comprehensive classification, calibration, and subgroup fairness metrics."""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, Sensitivity, Specificity, Brier score, and ECE."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    if len(np.unique(yt)) > 1:
        auroc = float(roc_auc_score(yt, yp))
        auprc = float(average_precision_score(yt, yp))
    else:
        auroc = float("nan")
        auprc = float("nan")

    preds = (yp >= threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (yt == 1)))
    tn = int(np.sum((preds == 0) & (yt == 0)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))

    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    brier = float(brier_score_loss(yt, yp))
    ece = compute_ece(yt, yp)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "brier": brier,
        "ece": ece,
    }


def compute_subgroup_fairness_gaps(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    strata: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Equalized Odds (TPR/FPR max gap) and AUROC disparity across demographic strata."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    st = np.asarray(strata)

    tprs, fprs, aurocs, pos_rates = [], [], [], []
    for grp in np.unique(st):
        m = st == grp
        if np.sum(m) < 5:
            continue
        yt_g, yp_g = yt[m], yp[m]
        pred_g = (yp_g >= threshold).astype(np.int64)
        pos_rates.append(float(np.mean(pred_g)))
        if np.sum(yt_g == 1) > 0:
            tprs.append(float(np.mean(pred_g[yt_g == 1] == 1)))
        if np.sum(yt_g == 0) > 0:
            fprs.append(float(np.mean(pred_g[yt_g == 0] == 1)))
        if len(np.unique(yt_g)) > 1:
            aurocs.append(float(roc_auc_score(yt_g, yp_g)))

    return {
        "demographic_parity_gap": float(max(pos_rates) - min(pos_rates)) if len(pos_rates) >= 2 else 0.0,
        "tpr_gap": float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0,
        "fpr_gap": float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0,
        "auroc_gap": float(max(aurocs) - min(aurocs)) if len(aurocs) >= 2 else 0.0,
    }
