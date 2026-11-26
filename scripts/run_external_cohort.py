"""CLI runner for harmonized external DUA cohorts (TADPOLE, OASIS-3, NACC, LASI-DAD)."""

from __future__ import annotations
import argparse
from pathlib import Path

from src.data.external_harmonizer import load_harmonized_csv
from src.models.baselines import XGBoostBaseline
from src.models.neurofusion_net import QNeuroFusionTrainer
from scripts.run_full_benchmark import evaluate_cv_models
