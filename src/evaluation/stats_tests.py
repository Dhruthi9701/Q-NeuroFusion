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
