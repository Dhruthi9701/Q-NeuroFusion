"""Assistive Cognitive Triage & Clinician/Caregiver Explainability Web Server."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Dict, List
from flask import Flask, jsonify, render_template, request
import numpy as np

from src.data.oasis_loader import load_oasis2_trajectories
from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory

app = Flask(__name__, template_folder="templates")

BUNDLE_PATH = Path("outputs/models/assistive_triage_bundle.pkl")
_BUNDLE: Dict[str, object] = {}


def _get_bundle() -> Dict[str, object]:
    global _BUNDLE
    if not _BUNDLE:
        if not BUNDLE_PATH.exists():
            raise RuntimeError(
                "Model bundle not found at outputs/models/assistive_triage_bundle.pkl. "
                "Run `python scripts/run_full_benchmark.py` first."
            )
        with BUNDLE_PATH.open("rb") as f:
            _BUNDLE = pickle.load(f)
    return _BUNDLE


ZONE_LABELS = {
    0: "Auto-Monitor Low Risk (Routine Community / Home Follow-up)",
    1: "High-Priority Early Intervention (Immediate Memory Clinic Referral)",
    2: "ABSTAIN & DEFER (Ambiguous MCI -> Order Low-Cost Blood Biomarker / Specialist Review)",
}


@app.route("/")
def index():
    return render_template("index.html")
