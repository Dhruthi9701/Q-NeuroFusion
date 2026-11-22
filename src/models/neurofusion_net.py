"""Unified Q-NeuroFusion v2 Architecture & Curriculum Trainer.

Integrates:
1. Disentangled Modality Tokenizers + Missing Modality Bank (`encoders.py`)
2. Pluggable Cross-Modal Fusion (`cross_attn` | `mps` | `vqc`)
3. Continuous-Time Delta-t Attention + Dilated Causal TCN (`mtand_tcn.py`)
4. Optional Unsupervised CORAL Domain Adaptation (`domain_adapt.py`)
5. Post-hoc Temperature Calibration + Modality Value-of-Information (VoI) Sensitivity
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.collate import TrajectoryDataset, collate_trajectories
from src.data.schema import MODALITY_ORDER, PatientTrajectory
from src.models.encoders import DisentangledFleximodalTokenizer
from src.models.fusion import (
    FleximodalCrossAttentionMoE,
    LocalObservableVQCFusion,
    MPSTensorFusion,
)
from src.models.temporal.domain_adapt import coral_alignment_loss
from src.models.temporal.mtand_tcn import ContinuousTimeMTANDTCN


