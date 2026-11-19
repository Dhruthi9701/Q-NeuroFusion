"""Leak-free standardization, patient-level stratified splitting, and PyTorch batching."""

from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory


class TrajectoryStandardizer:
    """Fit z-score scalers strictly on observed entries of training-fold subjects."""

    def __init__(self) -> None:
        self.means: Dict[str, np.ndarray] = {}
        self.stds: Dict[str, np.ndarray] = {}
        self._fitted = False
