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


@app.route("/api/demo_patients", methods=["GET"])
def list_demo_patients():
    bundle = _get_bundle()
    demos: List[PatientTrajectory] = list(bundle["demo_patients"])
    # Also attach 4 real OASIS-2 longitudinal patients for real-data walkthrough
    oasis_demos = load_oasis2_trajectories(exclude_cdr_leakage=True)[:4]
    all_pats = demos[:6] + oasis_demos

    items = []
    for idx, p in enumerate(all_pats):
        items.append(
            {
                "index": idx,
                "subject_id": p.subject_id,
                "cohort": p.cohort,
                "num_visits": p.num_visits,
                "edu_stratum": p.edu_stratum,
                "ground_truth_label": int(p.label),
            }
        )
    return jsonify({"patients": items})


@app.route("/api/evaluate_demo/<int:idx>", methods=["GET"])
def evaluate_demo(idx: int):
    bundle = _get_bundle()
    demos: List[PatientTrajectory] = list(bundle["demo_patients"])[:6] + load_oasis2_trajectories(exclude_cdr_leakage=True)[:4]
    idx = max(0, min(idx, len(demos) - 1))
    raw_pat = demos[idx]

    scaler = bundle["scaler"]
    trainer = bundle["trainer"]
    conformal = bundle["conformal"]

    norm_pat = scaler.transform([raw_pat])[0]
    expl = trainer.explain_patient(norm_pat, mc_samples=16)
    pred_sets, zones = conformal.predict_sets([expl["predicted_risk"]], [raw_pat.edu_stratum])

    expl["conformal_set"] = pred_sets[0]
    expl["triage_zone_code"] = int(zones[0])
    expl["triage_action"] = ZONE_LABELS[int(zones[0])]
    expl["edu_stratum"] = raw_pat.edu_stratum
    expl["cohort"] = raw_pat.cohort
    expl["ground_truth_label"] = int(raw_pat.label)
    return jsonify(expl)
