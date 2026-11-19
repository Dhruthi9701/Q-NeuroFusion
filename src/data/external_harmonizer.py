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


