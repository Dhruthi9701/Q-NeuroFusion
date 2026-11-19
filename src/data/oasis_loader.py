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


