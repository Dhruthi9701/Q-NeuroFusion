"""Phase 1 Classical, Survival, and Temporal Deep Learning Baselines.

Includes:
1. Summary Trajectory Feature Extractor (baseline, last-observed, rate-of-change slopes, masks)
2. `XGBoostBaseline` (Gradient Boosted Trees with native missing-value routing)
3. `CoxPHBaseline` (Penalized Cox Proportional Hazards predicting 3-year conversion risk)
4. `GRUDBaseline` (Che et al., 2018 - Exponential time-decay irregular clinical RNN)
5. `VanillaLongitudinalTransformer` (Concatenated inputs + discrete index positional encoding)
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.collate import TrajectoryDataset, collate_trajectories
from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory

TOTAL_RAW_DIM = sum(MODALITY_DIMS[m] for m in MODALITY_ORDER)


