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


