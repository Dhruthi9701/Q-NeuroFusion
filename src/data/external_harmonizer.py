"""Unified CSV harmonizer for DUA-gated cohorts (ADNI/TADPOLE, OASIS-3, NACC, LASI-DAD).

Once DUA approval is granted and raw CSVs are placed in `data/raw/`, this module
maps cohort-specific columns directly into canonical 5-modality `PatientTrajectory`
objects using `data/schemas/harmonization_schema.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory


def load_harmonized_csv(
    csv_path: str | Path,
    cohort_name: str,
    subject_col: str,
    time_years_col: str,
    label_col: str,
    schema_path: str | Path = "data/schemas/harmonization_schema.json",
) -> List[PatientTrajectory]:
    """Harmonize an external cohort CSV (TADPOLE, OASIS-3, NACC, LASI-DAD) into trajectories."""
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.sort_values([subject_col, time_years_col]).reset_index(drop=True)

    mod_map: Dict[str, List[str]] = {
        m: schema["modalities"][m]["cohort_mappings"].get(cohort_name, [])
        for m in MODALITY_ORDER
    }

    trajectories: List[PatientTrajectory] = []
    for subj_id, grp in df.groupby(subject_col, sort=True):
        grp = grp.sort_values(time_years_col).reset_index(drop=True)
        raw_t = pd.to_numeric(grp[time_years_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        t_years = np.maximum(0.0, raw_t - float(raw_t[0]))
        num_v = len(grp)

        feats = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
        f_masks = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}

        for m in MODALITY_ORDER:
            cols = mod_map[m]
            for c_idx, col_name in enumerate(cols[: MODALITY_DIMS[m]]):
                if col_name not in grp.columns:
                    continue
                if grp[col_name].dtype == object:
                    mapped = grp[col_name].astype(str).str.lower().map(
                        {"male": 1.0, "m": 1.0, "1": 1.0, "female": 0.0, "f": 0.0, "0": 0.0}
                    )
                    vals = pd.to_numeric(mapped, errors="coerce").to_numpy(dtype=np.float32)
                else:
                    vals = pd.to_numeric(grp[col_name], errors="coerce").to_numpy(dtype=np.float32)
                obs = ~np.isnan(vals)
                feats[m][obs, c_idx] = vals[obs]
                f_masks[m][obs, c_idx] = 1.0

        m_masks = {m: (f_masks[m].sum(axis=-1) > 0).astype(np.float32) for m in MODALITY_ORDER}
        label_val = int(pd.to_numeric(grp[label_col], errors="coerce").fillna(0).max() > 0)
        event_time = max(0.5, float(t_years[-1]))

        educ_val = float(feats["vascular_demo"][0, 2]) if f_masks["vascular_demo"][0, 2] > 0 else 12.0
        edu_stratum = "low_edu" if educ_val <= 8.0 else ("mid_edu" if educ_val <= 14.0 else "high_edu")
        age_val = float(feats["vascular_demo"][0, 0]) if f_masks["vascular_demo"][0, 0] > 0 else 72.0
        sex_val = float(feats["vascular_demo"][0, 1]) if f_masks["vascular_demo"][0, 1] > 0 else 0.0

        trajectories.append(
            PatientTrajectory(
                subject_id=f"{cohort_name}_{subj_id}",
                cohort=cohort_name,
                times_years=t_years,
                features=feats,
                feature_masks=f_masks,
                modality_masks=m_masks,
                label=label_val,
                event_time_years=event_time,
                edu_stratum=edu_stratum,
                sex_stratum="male" if sex_val > 0.5 else "female",
                age_stratum="75_plus" if age_val >= 75.0 else "under_75",
            )
        )

    return trajectories
