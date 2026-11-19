"""Biologically grounded multi-cohort fleximodal longitudinal trajectory generator.

Simulates two realistic population distributions for controlled ablations, missing-modality
stress testing, and Western -> Indian cross-cohort domain adaptation prior to DUA CSV placement:
1. `western_sim` (ADNI / OASIS-3 / NACC-like): Higher formal education (12-20 yrs), high MRI &
   fluid biomarker availability, predominantly amyloid/tau-driven progression.
2. `indian_sim` (LASI-DAD / SANSCOG-like): Wide literacy/education span (0-18 yrs), higher
   cardiometabolic/vascular pathology contribution, cultural-education floor effects on raw
   cognitive tests, and 75-85% natural MRI/plasma missingness in community screening.
"""

from __future__ import annotations

from typing import List
import numpy as np

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory


