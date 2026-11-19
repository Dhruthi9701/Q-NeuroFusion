"""Core data structures for longitudinal fleximodal trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict
import numpy as np

MODALITY_ORDER = ("mri", "fluid", "genetics", "cognitive", "vascular_demo")

MODALITY_DIMS: Dict[str, int] = {
    "mri": 6,
    "fluid": 4,
    "genetics": 2,
    "cognitive": 4,
    "vascular_demo": 6,
}


