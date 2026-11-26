"""CLI runner for harmonized external DUA cohorts (TADPOLE, OASIS-3, NACC, LASI-DAD)."""

from __future__ import annotations
import argparse
from pathlib import Path

from src.data.external_harmonizer import load_harmonized_csv
from src.models.baselines import XGBoostBaseline
from src.models.neurofusion_net import QNeuroFusionTrainer
from scripts.run_full_benchmark import evaluate_cv_models


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 5-fold CV on harmonized external cohort CSV")
    p.add_argument("--csv", type=Path, required=True, help="Path to cohort CSV in data/raw/")
    p.add_argument("--cohort", type=str, required=True, choices=["tadpole", "oasis3", "nacc", "lasidad"])
    p.add_argument("--subj-col", type=str, default="RID")
    p.add_argument("--time-col", type=str, default="Years_bl")
    p.add_argument("--label-col", type=str, default="DX_conv")
    return p.parse_args()
