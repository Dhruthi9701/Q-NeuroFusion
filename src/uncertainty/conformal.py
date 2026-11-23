"""Standard Split & Mondrian Group-Conditional Conformal Prediction for Assistive Triage.

Provides finite-sample distribution-free coverage guarantees `P(Y in C(X) | G = g) >= 1 - alpha`:
- Singleton `{0}` -> Routine Assistive Home Monitoring (Low Risk)
- Singleton `{1}` -> High-Priority Specialist Referral (Progressive Risk)
- Ambiguous `{0, 1}` (or empty set mapped conservatively to `{0, 1}`) -> ABSTAIN & DEFER
  (flag specialist review or trigger low-cost blood biomarker assay before MRI/PET).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = np.ceil((n + 1) * (1.0 - alpha)) / float(n)
    if level >= 1.0:
        return 1.0
    return float(np.quantile(scores, level, method="higher"))


class MondrianConformalTriage:
    """Group-conditional (Mondrian) or Marginal Split Conformal Selective Classifier."""

    def __init__(
        self,
        alpha: float = 0.10,
        mondrian: bool = True,
        min_group_cal_size: int = 8,
    ) -> None:
        self.alpha = float(alpha)
        self.mondrian = bool(mondrian)
        self.min_group_cal_size = int(min_group_cal_size)
        self.global_q: float = 0.90
        self.group_q: Dict[str, float] = {}
