"""Integration tests for the Assistive Cognitive Triage Flask API (`app/server.py`)."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.server import BUNDLE_PATH, app


@pytest.mark.skipif(not BUNDLE_PATH.exists(), reason="Benchmark bundle not generated yet.")
def test_assistive_triage_endpoints():
    client = app.test_client()

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"Q-NeuroFusion v2" in res_home.data

    res_list = client.get("/api/demo_patients")
    assert res_list.status_code == 200
    patients = res_list.get_json()["patients"]
    assert len(patients) >= 4

    res_demo = client.get("/api/evaluate_demo/0")
    assert res_demo.status_code == 200
    demo_payload = res_demo.get_json()
    assert 0.0 < demo_payload["predicted_risk"] < 1.0
    assert demo_payload["triage_zone_code"] in (0, 1, 2)
    assert isinstance(demo_payload["conformal_set"], list)

    # Custom rural/low-literacy intake with missing MRI and missing fluid biomarkers
    res_custom = client.post(
        "/api/evaluate_custom",
        json={
            "age": 72,
            "sex": "F",
            "education_years": 4,
            "hypertension": True,
            "diabetes": True,
            "visits": [
                {"time_years": 0.0, "mmse": 24.5},
                {"time_years": 1.3, "mmse": 21.0},
            ],
        },
    )
    assert res_custom.status_code == 200
    c_data = res_custom.get_json()
    assert c_data["edu_stratum"] == "low_edu"
    assert len(c_data["recommended_next_tests"]) >= 2
