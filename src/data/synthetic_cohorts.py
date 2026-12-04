"""Biologically grounded 36-Month Prognostic MCI-to-Dementia Trajectory Generator.

Strict Prospective Clinical Horizon Definition (Priority 1):
- Baseline Cohort State (`t = 0`): All simulated subjects enter at Mild Cognitive Impairment
  (MCI) screening intake.
- Observation Window (`t in [0.0, 1.8]` years): 2 to 5 irregularly spaced early follow-up
  visits prior to the prognostic decision point (`t_landmark = 1.8` years).
- Prediction Target & Fixed Horizon (`tau = 3.0` years = 36 months from baseline):
  Binary indicator `Y = I[T_conversion <= 3.0 years]`, cleanly separating Stable MCI (`sMCI`,
  `Y = 0`, censored/conversion > 36 months) from Progressive MCI (`pMCI`, `Y = 1`, incident
  dementia onset within 36 months).
- Preserves full ground-truth latent biomarker tensors in `metadata['_ground_truth_latest']`
  strictly forheld-out Value-of-Information (VoI) biomarker acquisition experiments (never
  visible to any model unless that biomarker is explicitly ordered!).
"""

from __future__ import annotations

from typing import List
import numpy as np

from src.data.schema import MODALITY_DIMS, MODALITY_ORDER, PatientTrajectory


def generate_fleximodal_cohort(
    n_subjects: int = 600,
    cohort_type: str = "western_sim",
    seed: int = 42,
    override_missing_rate: float | None = None,
    horizon_years: float = 3.0,
) -> List[PatientTrajectory]:
    """Generate prospective MCI screening trajectories with fixed 36-month conversion target."""
    rng = np.random.default_rng(seed)
    is_indian = cohort_type == "indian_sim"
    trajectories: List[PatientTrajectory] = []

    if override_missing_rate is not None:
        p_miss = {
            "mri": float(override_missing_rate),
            "fluid": float(override_missing_rate),
            "genetics": min(0.92, float(override_missing_rate) * 0.85),
            "cognitive": min(0.30, float(override_missing_rate) * 0.2),
            "vascular_demo": 0.0,
        }
    elif is_indian:
        p_miss = {"mri": 0.80, "fluid": 0.72, "genetics": 0.65, "cognitive": 0.05, "vascular_demo": 0.0}
    else:
        p_miss = {"mri": 0.22, "fluid": 0.32, "genetics": 0.15, "cognitive": 0.03, "vascular_demo": 0.0}

    for idx in range(n_subjects):
        # 2 to 5 irregular early observation visits strictly within [0.0, 1.8] years
        num_visits = int(rng.integers(2, 6))
        raw_gaps = rng.gamma(shape=1.8, scale=0.26, size=num_visits - 1).astype(np.float32)
        raw_gaps = np.clip(raw_gaps, 0.18, 0.75)
        t_years = np.concatenate([[0.0], np.cumsum(raw_gaps)]).astype(np.float32)
        t_years = np.minimum(t_years, 1.80)

        age0 = float(np.clip(rng.normal(68.5 if is_indian else 73.0, 6.8), 52.0, 90.0))
        sex_male = float(rng.binomial(1, 0.48))
        if is_indian:
            educ = float(
                np.clip(
                    rng.choice([rng.normal(4.5, 3.0), rng.normal(12.5, 3.4)], p=[0.50, 0.50]),
                    0.0,
                    20.0,
                )
            )
            ses = float(rng.integers(1, 6))
            htn = float(rng.binomial(1, 0.56))
            dm = float(rng.binomial(1, 0.38))
            apoe4 = float(rng.choice([0, 1, 2], p=[0.76, 0.21, 0.03]))
        else:
            educ = float(np.clip(rng.normal(15.6, 2.6), 6.0, 22.0))
            ses = float(rng.integers(1, 5))
            htn = float(rng.binomial(1, 0.40))
            dm = float(rng.binomial(1, 0.19))
            apoe4 = float(rng.choice([0, 1, 2], p=[0.62, 0.32, 0.06]))

        prs = float(rng.normal(0.28 * apoe4, 0.85))

        # Latent Alzheimer's + Vascular neuropathology & continuous conversion time T_conv
        amyloid_tau_drive = 0.65 * apoe4 + 0.42 * prs + 0.04 * (age0 - 70.0) + float(rng.normal(0.0, 0.55))
        vascular_drive = (0.58 * htn + 0.62 * dm) * (1.35 if is_indian else 0.75) + float(rng.normal(0.0, 0.32))
        cognitive_reserve = 0.07 * (educ - 12.0)

        # Cross-modal multiplicative synergy (amyloid-tau x vascular burden)
        synergy = 0.52 * np.tanh(amyloid_tau_drive) * np.maximum(0.0, vascular_drive)
        annual_slope = float(
            np.clip(
                0.22 + 0.30 * np.maximum(0.0, amyloid_tau_drive) + 0.24 * np.maximum(0.0, vascular_drive) + synergy - 0.08 * cognitive_reserve + rng.normal(0.0, 0.08),
                0.02,
                1.50,
            )
        )
        baseline_pathology = float(0.50 * amyloid_tau_drive + 0.38 * vascular_drive - 0.24 * cognitive_reserve + rng.normal(0.0, 0.35))

        # Threshold crossing time T_conv to clinical dementia (threshold = 1.35 latent units)
        latent_gap = max(0.15, 1.35 - baseline_pathology)
        true_conv_time = float(latent_gap / annual_slope + rng.normal(0.0, 0.22))
        true_conv_time = max(float(t_years[-1]) + 0.15, true_conv_time)

        # Explicit 36-month fixed-horizon binary endpoint
        label = int(true_conv_time <= float(horizon_years))
        event_time = min(true_conv_time, float(horizon_years) + 1.5)

        feats = {m: np.zeros((num_visits, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
        f_masks = {m: np.zeros((num_visits, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
        full_latest_oracle = {}

        has_genetics = rng.random() >= p_miss["genetics"]

        for v_idx, t in enumerate(t_years):
            burden_t = baseline_pathology + annual_slope * float(t) + float(rng.normal(0.0, 0.11))

            # True underlying biological values at visit v_idx
            etiv = float(rng.normal(1480.0 + 95.0 * sex_male, 105.0))
            nwbv = float(np.clip(0.76 - 0.003 * (age0 + t - 65.0) - 0.025 * burden_t + rng.normal(0.0, 0.010), 0.62, 0.85))
            asf = float(1755.0 / etiv)
            hippo = float(np.clip(0.0052 - 0.00052 * burden_t - 0.00022 * amyloid_tau_drive + rng.normal(0.0, 0.00020), 0.0028, 0.0068))
            ento = float(np.clip(3.45 - 0.32 * burden_t + rng.normal(0.0, 0.14), 2.0, 4.3))
            vent = float(np.clip(0.022 + 0.0072 * burden_t + 0.0035 * vascular_drive + rng.normal(0.0, 0.0025), 0.008, 0.065))
            mri_vec = np.array([nwbv, etiv, asf, hippo, ento, vent], dtype=np.float32)

            ptau = float(np.clip(0.35 + 0.34 * amyloid_tau_drive + 0.20 * burden_t + rng.normal(0.0, 0.09), 0.05, 2.6))
            abeta = float(np.clip(0.095 - 0.016 * amyloid_tau_drive - 0.008 * burden_t + rng.normal(0.0, 0.006), 0.035, 0.14))
            nfl = float(np.clip(18.0 + 6.5 * burden_t + 4.8 * vascular_drive + rng.normal(0.0, 2.8), 5.0, 85.0))
            gfap = float(np.clip(115.0 + 42.0 * amyloid_tau_drive + 28.0 * burden_t + rng.normal(0.0, 15.0), 35.0, 420.0))
            fluid_vec = np.array([ptau, abeta, nfl, gfap], dtype=np.float32)

            gen_vec = np.array([apoe4, prs], dtype=np.float32)

            literacy_bias = -2.6 * max(0.0, (8.0 - educ) / 8.0)
            mmse = float(np.clip(28.5 - 1.95 * max(0.0, burden_t) + literacy_bias + rng.normal(0.0, 0.95), 14.0, 30.0))
            cdr_sb = float(np.clip(0.5 + 0.80 * max(0.0, burden_t) + rng.normal(0.0, 0.30), 0.0, 4.5))
            mem_z = float(-0.70 * burden_t - 0.28 * amyloid_tau_drive + 0.15 * cognitive_reserve + rng.normal(0.0, 0.40))
            exec_z = float(-0.58 * burden_t - 0.38 * vascular_drive + 0.22 * (educ - 10.0) / 5.0 + rng.normal(0.0, 0.40))
            cog_vec = np.array([mmse, cdr_sb, mem_z, exec_z], dtype=np.float32)

            vasc_vec = np.array([age0 + float(t), sex_male, educ, ses, htn, dm], dtype=np.float32)

            if v_idx == num_visits - 1:
                full_latest_oracle = {
                    "mri": mri_vec.copy(),
                    "fluid": fluid_vec.copy(),
                    "genetics": gen_vec.copy(),
                    "cognitive": cog_vec.copy(),
                }

            if rng.random() >= p_miss["mri"]:
                feats["mri"][v_idx] = mri_vec
                f_masks["mri"][v_idx] = 1.0
            if rng.random() >= p_miss["fluid"]:
                feats["fluid"][v_idx] = fluid_vec
                f_masks["fluid"][v_idx] = 1.0
            if has_genetics:
                feats["genetics"][v_idx] = gen_vec
                f_masks["genetics"][v_idx] = 1.0
            if rng.random() >= p_miss["cognitive"]:
                feats["cognitive"][v_idx] = cog_vec
                f_masks["cognitive"][v_idx] = 1.0

            feats["vascular_demo"][v_idx] = vasc_vec
            f_masks["vascular_demo"][v_idx] = 1.0

        m_masks = {m: (f_masks[m].sum(axis=-1) > 0).astype(np.float32) for m in MODALITY_ORDER}
        edu_stratum = "low_edu" if educ <= 8.0 else ("mid_edu" if educ <= 14.0 else "high_edu")

        trajectories.append(
            PatientTrajectory(
                subject_id=f"{cohort_type}_{idx:04d}",
                cohort=cohort_type,
                times_years=t_years,
                features=feats,
                feature_masks=f_masks,
                modality_masks=m_masks,
                label=label,
                event_time_years=event_time,
                edu_stratum=edu_stratum,
                sex_stratum="male" if sex_male > 0.5 else "female",
                age_stratum="75_plus" if age0 >= 75.0 else "under_75",
                metadata={
                    "educ": educ,
                    "baseline_age": age0,
                    "true_conv_time": round(true_conv_time, 3),
                    "horizon_years": float(horizon_years),
                    "_oracle_latest": full_latest_oracle,
                },
            )
        )

    return trajectories
