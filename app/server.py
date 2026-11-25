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


@app.route("/api/evaluate_custom", methods=["POST"])
def evaluate_custom():
    """Evaluate a custom community/clinical intake record with arbitrary missing modalities."""
    payload = request.get_json(force=True)
    bundle = _get_bundle()
    scaler = bundle["scaler"]
    trainer = bundle["trainer"]
    conformal = bundle["conformal"]

    visits = payload.get("visits", [])
    if not visits:
        return jsonify({"error": "At least one visit is required."}), 400

    num_v = len(visits)
    t_years = np.array([float(v.get("time_years", i * 0.5)) for i, v in enumerate(visits)], dtype=np.float32)
    t_years = np.maximum(0.0, t_years - float(t_years[0]))

    feats = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
    f_masks = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}

    age0 = float(payload.get("age", 70.0))
    sex_male = 1.0 if str(payload.get("sex", "F")).upper().startswith("M") else 0.0
    educ = float(payload.get("education_years", 10.0))
    ses = float(payload.get("ses", 3.0))
    htn = 1.0 if payload.get("hypertension", False) else 0.0
    dm = 1.0 if payload.get("diabetes", False) else 0.0

    for i, v in enumerate(visits):
        feats["vascular_demo"][i] = np.array([age0 + float(t_years[i]), sex_male, educ, ses, htn, dm], dtype=np.float32)
        f_masks["vascular_demo"][i] = 1.0

        if v.get("mmse") is not None and str(v.get("mmse")) != "":
            feats["cognitive"][i, 0] = float(v["mmse"])
            f_masks["cognitive"][i, 0] = 1.0

        if v.get("nwbv") is not None and str(v.get("nwbv")) != "":
            feats["mri"][i, 0] = float(v["nwbv"])
            f_masks["mri"][i, 0] = 1.0

        if v.get("ptau") is not None and str(v.get("ptau")) != "":
            feats["fluid"][i, 0] = float(v["ptau"])
            f_masks["fluid"][i, 0] = 1.0

        if payload.get("apoe4") is not None and str(payload.get("apoe4")) != "":
            feats["genetics"][i, 0] = float(payload["apoe4"])
            f_masks["genetics"][i, 0] = 1.0

    m_masks = {m: (f_masks[m].sum(axis=-1) > 0).astype(np.float32) for m in MODALITY_ORDER}
    edu_stratum = "low_edu" if educ <= 8.0 else ("mid_edu" if educ <= 14.0 else "high_edu")

    pat = PatientTrajectory(
        subject_id="CUSTOM_INTAKE",
        cohort="community_intake",
        times_years=t_years,
        features=feats,
        feature_masks=f_masks,
        modality_masks=m_masks,
        label=0,
        event_time_years=max(0.5, float(t_years[-1])),
        edu_stratum=edu_stratum,
        sex_stratum="male" if sex_male > 0.5 else "female",
        age_stratum="75_plus" if age0 >= 75.0 else "under_75",
    )

    norm_pat = scaler.transform([pat])[0]
    expl = trainer.explain_patient(norm_pat, mc_samples=16)
    pred_sets, zones = conformal.predict_sets([expl["predicted_risk"]], [edu_stratum])

    expl["conformal_set"] = pred_sets[0]
    expl["triage_zone_code"] = int(zones[0])
    expl["triage_action"] = ZONE_LABELS[int(zones[0])]
    expl["edu_stratum"] = edu_stratum
    return jsonify(expl)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
