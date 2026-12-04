"""Real OASIS-2 Longitudinal dataset downloader and horizon-explicit trajectory builder.

Clinical Endpoint & Prediction Horizon Specification (Priority 1):
- Population: 150 older adults (ages 60-96, 373 MRI sessions) from the Washington
  University OASIS-2 longitudinal study.
- Observation Window & Anti-Leakage Protocol:
  1. `CDR` is 100% masked out of all input tensors (`exclude_cdr_leakage=True`), because
     clinical dementia adjudication (`Group`) in OASIS-2 is defined directly by `CDR >= 0.5`.
  2. Observation visits are restricted to a maximum baseline-referenced observation window
     `obs_window_years` (default 3.0 years = 36 months) so feature history length is bounded.
  3. For incident converters (`Group == 'Converted'`), post-conversion visits (`CDR >= 0.5`)
     are censored so prediction uses strictly pre-conversion (`CDR == 0`) baseline/follow-up
     visits to forecast subsequent 36-month conversion / clinical dementia status.
"""

from __future__ import annotations

from pathlib import Path
from typing import List
import urllib.request
import numpy as np
import pandas as pd

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory

OASIS2_URLS = [
    "https://raw.githubusercontent.com/multivacplatform/multivac-dl/master/data/mri-and-alzheimers/oasis_longitudinal.csv",
    "https://sites.wustl.edu/oasisbrains/files/2024/04/oasis_longitudinal.csv",
]


def download_oasis2_csv(dest_path: str | Path = "data/raw/oasis_longitudinal.csv") -> Path:
    """Download OASIS-2 longitudinal CSV if not already cached locally."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 5000:
        return dest

    last_err: Exception | None = None
    for url in OASIS2_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Q-NeuroFusion-Research/2.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                content = resp.read()
            if len(content) > 5000 and b"Subject ID" in content:
                dest.write_bytes(content)
                return dest
        except Exception as exc:  # pragma: no cover
            last_err = exc
            continue
    raise RuntimeError(f"Failed to download OASIS-2 CSV from mirrors. Last error: {last_err}")


def _education_stratum(educ_years: float) -> str:
    if np.isnan(educ_years) or educ_years <= 12.0:
        return "low_edu"
    if educ_years <= 15.0:
        return "mid_edu"
    return "high_edu"


def load_oasis2_trajectories(
    csv_path: str | Path = "data/raw/oasis_longitudinal.csv",
    exclude_cdr_leakage: bool = True,
    censor_converted_post_onset: bool = True,
    obs_window_years: float = 3.0,
) -> List[PatientTrajectory]:
    """Parse OASIS-2 CSV into horizon-bounded, leak-free `PatientTrajectory` records."""
    path = download_oasis2_csv(csv_path)
    df = pd.read_csv(path)
    df = df.sort_values(["Subject ID", "MR Delay"]).reset_index(drop=True)

    trajectories: List[PatientTrajectory] = []

    for subj_id, grp in df.groupby("Subject ID", sort=True):
        grp = grp.sort_values("MR Delay").reset_index(drop=True)
        group_str = str(grp["Group"].iloc[0]).strip()
        final_cdr = float(grp["CDR"].dropna().iloc[-1]) if grp["CDR"].notna().any() else 0.0

        # Clinically adjudicated endpoint: CDR >= 0.5 dementia / incident conversion
        label = 1 if (group_str in ("Demented", "Converted") or final_cdr >= 0.5) else 0
        total_span_years = max(0.25, float(grp["MR Delay"].max() - grp["MR Delay"].iloc[0]) / 365.25)

        # Strictly censor post-onset visits for incident converters
        if censor_converted_post_onset and group_str == "Converted" and len(grp) > 1:
            pre_conv = grp[grp["CDR"].fillna(0.0) == 0.0]
            if len(pre_conv) >= 1:
                grp = pre_conv.reset_index(drop=True)

        # Bound observation window to <= obs_window_years (default 36 months from baseline)
        rel_years = (grp["MR Delay"].to_numpy(dtype=np.float32) - float(grp["MR Delay"].iloc[0])) / 365.25
        in_window = rel_years <= float(obs_window_years)
        if np.any(in_window):
            grp = grp.loc[in_window].reset_index(drop=True)

        t_years = (grp["MR Delay"].to_numpy(dtype=np.float32) - float(grp["MR Delay"].iloc[0])) / 365.25
        t_years = np.maximum(0.0, t_years)
        num_v = len(grp)

        feats = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
        f_masks = {m: np.zeros((num_v, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}

        # 1. MRI modality: [nWBV, eTIV, ASF, 0, 0, 0]
        for idx, col in enumerate(["nWBV", "eTIV", "ASF"]):
            vals = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=np.float32)
            obs = ~np.isnan(vals)
            feats["mri"][obs, idx] = vals[obs]
            f_masks["mri"][obs, idx] = 1.0

        # 2. Fluid & 3. Genetics: naturally unobserved in OASIS-2

        # 4. Cognitive modality: [MMSE, CDR (masked!), 0, 0]
        mmse_vals = pd.to_numeric(grp["MMSE"], errors="coerce").to_numpy(dtype=np.float32)
        mmse_obs = ~np.isnan(mmse_vals)
        feats["cognitive"][mmse_obs, 0] = mmse_vals[mmse_obs]
        f_masks["cognitive"][mmse_obs, 0] = 1.0

        if not exclude_cdr_leakage:
            cdr_vals = pd.to_numeric(grp["CDR"], errors="coerce").to_numpy(dtype=np.float32)
            cdr_obs = ~np.isnan(cdr_vals)
            feats["cognitive"][cdr_obs, 1] = cdr_vals[cdr_obs]
            f_masks["cognitive"][cdr_obs, 1] = 1.0

        # 5. Vascular & Socio-Demographic: [Age, Sex_Male, EDUC, SES, 0, 0]
        age_vals = pd.to_numeric(grp["Age"], errors="coerce").to_numpy(dtype=np.float32)
        age_obs = ~np.isnan(age_vals)
        feats["vascular_demo"][age_obs, 0] = age_vals[age_obs]
        f_masks["vascular_demo"][age_obs, 0] = 1.0

        sex_vals = (grp["M/F"].astype(str).str.strip().str.upper() == "M").to_numpy(dtype=np.float32)
        feats["vascular_demo"][:, 1] = sex_vals
        f_masks["vascular_demo"][:, 1] = 1.0

        educ_vals = pd.to_numeric(grp["EDUC"], errors="coerce").to_numpy(dtype=np.float32)
        educ_obs = ~np.isnan(educ_vals)
        feats["vascular_demo"][educ_obs, 2] = educ_vals[educ_obs]
        f_masks["vascular_demo"][educ_obs, 2] = 1.0

        ses_vals = pd.to_numeric(grp["SES"], errors="coerce").to_numpy(dtype=np.float32)
        ses_obs = ~np.isnan(ses_vals)
        feats["vascular_demo"][ses_obs, 3] = ses_vals[ses_obs]
        f_masks["vascular_demo"][ses_obs, 3] = 1.0

        m_masks = {m: (f_masks[m].sum(axis=-1) > 0).astype(np.float32) for m in MODALITY_ORDER}

        base_educ = float(educ_vals[0]) if educ_obs[0] else np.nan
        base_age = float(age_vals[0]) if age_obs[0] else 75.0
        base_sex = "male" if sex_vals[0] > 0.5 else "female"

        trajectories.append(
            PatientTrajectory(
                subject_id=str(subj_id),
                cohort="oasis2",
                times_years=t_years,
                features=feats,
                feature_masks=f_masks,
                modality_masks=m_masks,
                label=label,
                event_time_years=total_span_years,
                edu_stratum=_education_stratum(base_educ),
                sex_stratum=base_sex,
                age_stratum="75_plus" if base_age >= 75.0 else "under_75",
                metadata={
                    "raw_group": group_str,
                    "baseline_age": base_age,
                    "educ": float(np.nan_to_num(base_educ, nan=12.0)),
                    "horizon_years": 3.0,
                },
            )
        )

    return trajectories
