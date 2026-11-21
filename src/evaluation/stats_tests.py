"""Non-parametric DeLong AUROC test and paired bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


