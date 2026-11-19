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


@dataclass
class PatientTrajectory:
    """Single patient's irregular multi-visit multimodal record."""

    subject_id: str
    cohort: str
    times_years: np.ndarray  # (T,) monotonic elapsed years from baseline (t_0 = 0)
    features: Dict[str, np.ndarray]  # modality -> (T, D_m) float32
    feature_masks: Dict[str, np.ndarray]  # modality -> (T, D_m) float32 in {0, 1}
    modality_masks: Dict[str, np.ndarray]  # modality -> (T,) float32 in {0, 1}
    label: int  # 1 = converter / dementia progression, 0 = stable / nondemented
    event_time_years: float  # Follow-up or conversion horizon in years (> 0)
    edu_stratum: str = "mid_edu"  # low_edu | mid_edu | high_edu
    sex_stratum: str = "female"  # female | male
    age_stratum: str = "under_75"  # under_75 | 75_plus
    metadata: Dict[str, float | str] = field(default_factory=dict)

    @property
    def num_visits(self) -> int:
        return int(self.times_years.shape[0])

    @property
    def deltas_years(self) -> np.ndarray:
        """Elapsed time delta_t between consecutive visits, shape (T,)."""
        if self.num_visits <= 1:
            return np.zeros_like(self.times_years, dtype=np.float32)
        dt = np.zeros_like(self.times_years, dtype=np.float32)
        dt[1:] = np.maximum(0.0, self.times_years[1:] - self.times_years[:-1])
        return dt
