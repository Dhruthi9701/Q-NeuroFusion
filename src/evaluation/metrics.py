"""Comprehensive classification, calibration, and subgroup fairness metrics."""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


