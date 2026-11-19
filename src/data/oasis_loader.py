"""Real OASIS-2 Longitudinal dataset downloader and leak-free trajectory builder.

Important methodological safeguard:
In OASIS-2, clinical `Group` (Demented vs Nondemented) is directly adjudicated via
the Clinical Dementia Rating (`CDR >= 0.5`). Including raw `CDR` as an input feature
creates trivial target leakage (~0.99 AUROC). By default (`exclude_cdr_leakage=True`),
`CDR` is masked out of input features so models must predict cognitive decline/dementia
status genuinely from MRI volumetrics (`nWBV`, `eTIV`, `ASF`), `MMSE`, irregular visit
timing (`MR Delay`), and socio-demographics (`Age`, `Sex`, `EDUC`, `SES`).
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
            req = urllib.request.Request(url, headers={"User-Agent": "Q-NeuroFusion-Research/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                content = resp.read()
            if len(content) > 5000 and b"Subject ID" in content:
                dest.write_bytes(content)
                return dest
        except Exception as exc:  # pragma: no cover - fallback loop
            last_err = exc
            continue
    raise RuntimeError(f"Failed to download OASIS-2 CSV from mirrors. Last error: {last_err}")


def _education_stratum(educ_years: float) -> str:
    if np.isnan(educ_years) or educ_years <= 12.0:
        return "low_edu"
    if educ_years <= 15.0:
        return "mid_edu"
    return "high_edu"
