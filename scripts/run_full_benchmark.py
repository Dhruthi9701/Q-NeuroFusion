"""Master Reproducible Benchmark, Ablation, Fairness & Quantum Diagnostic Runner.

Executes all 4 core empirical studies with strict patient-level 5-fold stratified splits:
1. Real OASIS-2 Longitudinal Benchmark (N=150 subjects, CDR-leakage-masked)
2. 5-Modality Missingness Stress-Test Curve (0%, 30%, 60%, 85% modality dropout)
3. Cross-Modal Fusion Sample-Efficiency Sweep (Cross-Attn vs MPS vs Local-VQC)
   + Nature-Communications Quantum Kernel & Barren-Plateau Concentration Diagnostics
4. Western -> Indian Unsupervised CORAL Domain Adaptation + Mondrian Conformal
   Selective Triage & Education-Stratum Fairness Audit.

Saves JSON results, publication-ready 300-DPI figures, and the trained model bundle
for the interactive Assistive Triage Dashboard (`app/server.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Callable, Dict, List, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.collate import (
    TrajectoryStandardizer,
    apply_modality_dropout,
    get_patient_kfold_splits,
)
from src.data.oasis_loader import load_oasis2_trajectories
from src.data.schema import PatientTrajectory
from src.data.synthetic_cohorts import generate_fleximodal_cohort
from src.evaluation.metrics import compute_binary_metrics, compute_subgroup_fairness_gaps
from src.evaluation.quantum_diag import run_quantum_concentration_diagnostics
from src.evaluation.stats_tests import delong_roc_test, paired_bootstrap_ci
from src.models.baselines import (
    CoxPHBaseline,
    TorchTemporalBaselineWrapper,
    XGBoostBaseline,
)
from src.models.neurofusion_net import QNeuroFusionTrainer
from src.uncertainty.conformal import MondrianConformalTriage
from src.uncertainty.triage_policy import evaluate_triage_and_fairness


