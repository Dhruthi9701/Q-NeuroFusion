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

    def calibrate(
        self,
        y_cal: Sequence[int] | np.ndarray,
        prob_cal: Sequence[float] | np.ndarray,
        strata_cal: Sequence[str],
    ) -> "MondrianConformalTriage":
        yt = np.asarray(y_cal, dtype=np.int64)
        yp = np.clip(np.asarray(prob_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        st = np.asarray(strata_cal)

        # Nonconformity score s(x, y) = 1 - p_hat(y | x)
        p_true = np.where(yt == 1, yp, 1.0 - yp)
        scores = 1.0 - p_true
        self.global_q = _conformal_quantile(scores, self.alpha)

        self.group_q = {}
        if self.mondrian:
            for grp in np.unique(st):
                grp_scores = scores[st == grp]
                if len(grp_scores) >= self.min_group_cal_size:
                    self.group_q[str(grp)] = _conformal_quantile(grp_scores, self.alpha)
                else:
                    # Conservative max shrinkage when calibration subgroup is tiny
                    grp_q = _conformal_quantile(grp_scores, self.alpha)
                    self.group_q[str(grp)] = max(self.global_q, grp_q)

        return self

    def predict_sets(
        self,
        prob_test: Sequence[float] | np.ndarray,
        strata_test: Sequence[str],
    ) -> Tuple[List[List[int]], np.ndarray]:
        """Return `(prediction_sets, triage_zones)` for test patients.

        `triage_zones` encoding:
          - `0`: Auto-Low-Risk (`{0}`)
          - `1`: Auto-High-Risk (`{1}`)
          - `2`: ABSTAIN / DEFER (`{0, 1}`)
        """
        yp = np.clip(np.asarray(prob_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        st = np.asarray(strata_test)

        pred_sets: List[List[int]] = []
        zones = np.zeros(len(yp), dtype=np.int64)

        for i in range(len(yp)):
            q_thr = self.group_q.get(str(st[i]), self.global_q) if self.mondrian else self.global_q
            s0 = yp[i]  # 1 - P(Y=0|x) = P(Y=1|x)
            s1 = 1.0 - yp[i]  # 1 - P(Y=1|x) = P(Y=0|x)

            c_set: List[int] = []
            if s0 <= q_thr:
                c_set.append(0)
            if s1 <= q_thr:
                c_set.append(1)

            # Safety-critical clinical rule: map empty set to conservative abstention `{0, 1}`
            if len(c_set) == 0:
                c_set = [0, 1]

            pred_sets.append(c_set)
            if c_set == [0]:
                zones[i] = 0
            elif c_set == [1]:
                zones[i] = 1
            else:
                zones[i] = 2

        return pred_sets, zones
