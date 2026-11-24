"""Comprehensive unit & methodological integrity test suite for Q-NeuroFusion v2."""

from __future__ import annotations

import copy
import numpy as np
import pytest
import torch

from src.data.collate import (
    TrajectoryStandardizer,
    collate_trajectories,
    get_patient_kfold_splits,
)
from src.data.oasis_loader import load_oasis2_trajectories
from src.data.synthetic_cohorts import generate_fleximodal_cohort
from src.evaluation.quantum_diag import run_quantum_concentration_diagnostics
from src.evaluation.stats_tests import delong_roc_test
from src.models.neurofusion_net import QNeuroFusionNet, QNeuroFusionTrainer
from src.models.temporal.mtand_tcn import ContinuousTimeMTANDTCN
from src.uncertainty.conformal import MondrianConformalTriage
from src.uncertainty.triage_policy import evaluate_triage_and_fairness


