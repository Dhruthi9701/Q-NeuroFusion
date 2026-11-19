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


def generate_fleximodal_cohort(
    n_subjects: int = 600,
    cohort_type: str = "western_sim",
    seed: int = 42,
    override_missing_rate: float | None = None,
) -> List[PatientTrajectory]:
    """Generate realistic irregular longitudinal 5-modality patient trajectories."""
    rng = np.random.default_rng(seed)
    is_indian = cohort_type == "indian_sim"
    trajectories: List[PatientTrajectory] = []

    # Natural modality missingness probabilities per visit
    if override_missing_rate is not None:
        p_miss = {
            "mri": float(override_missing_rate),
            "fluid": float(override_missing_rate),
            "genetics": min(0.85, float(override_missing_rate) * 0.8),
            "cognitive": min(0.25, float(override_missing_rate) * 0.2),
            "vascular_demo": 0.0,
        }
    elif is_indian:
        p_miss = {"mri": 0.82, "fluid": 0.72, "genetics": 0.65, "cognitive": 0.05, "vascular_demo": 0.0}
    else:
        p_miss = {"mri": 0.22, "fluid": 0.35, "genetics": 0.12, "cognitive": 0.03, "vascular_demo": 0.0}

    for idx in range(n_subjects):
        num_visits = int(rng.integers(2, 7))  # 2 to 6 irregular visits
        raw_gaps = rng.gamma(shape=2.0, scale=0.45, size=num_visits - 1).astype(np.float32)
        raw_gaps = np.clip(raw_gaps, 0.25, 2.2)
        t_years = np.concatenate([[0.0], np.cumsum(raw_gaps)]).astype(np.float32)

        # Socio-demographics & genetics
        age0 = float(np.clip(rng.normal(68.5 if is_indian else 73.0, 6.8), 52.0, 90.0))
        sex_male = float(rng.binomial(1, 0.48))
        if is_indian:
            # Bimodal rural/urban literacy & schooling distribution (0 to 18 yrs)
            educ = float(
                np.clip(
                    rng.choice([rng.normal(4.5, 3.2), rng.normal(12.5, 3.5)], p=[0.52, 0.48]),
                    0.0,
                    20.0,
                )
            )
            ses = float(rng.integers(1, 6))  # 1 (high) to 5 (low socioeconomic resource)
            htn = float(rng.binomial(1, 0.56))
            dm = float(rng.binomial(1, 0.38))
            apoe4 = float(rng.choice([0, 1, 2], p=[0.76, 0.21, 0.03]))
        else:
            educ = float(np.clip(rng.normal(15.6, 2.6), 6.0, 22.0))
            ses = float(rng.integers(1, 5))
            htn = float(rng.binomial(1, 0.40))
            dm = float(rng.binomial(1, 0.19))
            apoe4 = float(rng.choice([0, 1, 2], p=[0.62, 0.32, 0.06]))

        prs = float(rng.normal(0.25 * apoe4, 0.9))

        # Latent Alzheimer's + Vascular neuropathology & rate of progression
        amyloid_tau_drive = 0.55 * apoe4 + 0.35 * prs + 0.04 * (age0 - 70.0) + float(rng.normal(0.0, 0.65))
        vascular_drive = (0.55 * htn + 0.60 * dm) * (1.35 if is_indian else 0.75) + float(rng.normal(0.0, 0.35))
        cognitive_reserve = 0.065 * (educ - 12.0)

        # Multiplicative cross-modal interaction term (amyloid x vascular synergy)
        synergy = 0.42 * np.tanh(amyloid_tau_drive) * np.maximum(0.0, vascular_drive)
        annual_slope = float(
            np.clip(
                0.18 + 0.24 * np.maximum(0.0, amyloid_tau_drive) + 0.20 * np.maximum(0.0, vascular_drive) + synergy - 0.08 * cognitive_reserve + rng.normal(0.0, 0.10),
                0.01,
                1.35,
            )
        )
        baseline_pathology = float(0.45 * amyloid_tau_drive + 0.35 * vascular_drive - 0.25 * cognitive_reserve + rng.normal(0.0, 0.40))

        # 3-year conversion risk governed by baseline pathology + trajectory slope
        logit_conv = -1.15 + 1.15 * baseline_pathology + 2.35 * (annual_slope - 0.35)
        prob_conv = 1.0 / (1.0 + np.exp(-float(np.clip(logit_conv, -10.0, 10.0))))
        label = int(rng.binomial(1, prob_conv))
        event_time = float(t_years[-1] + rng.uniform(0.3, 1.5)) if label == 0 else float(np.clip(3.2 - 0.9 * annual_slope + rng.uniform(0.2, 1.0), 0.4, 3.5))

        feats = {m: np.zeros((num_visits, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}
        f_masks = {m: np.zeros((num_visits, MODALITY_DIMS[m]), dtype=np.float32) for m in MODALITY_ORDER}

        # Subject-level availability for static/expensive modalities (e.g., rural subject never gets MRI)
        has_genetics = rng.random() >= p_miss["genetics"]

        for v_idx, t in enumerate(t_years):
            burden_t = baseline_pathology + annual_slope * float(t) + float(rng.normal(0.0, 0.15))

            # 1. MRI: [nwbv, etiv, asf, hippocampus_norm, entorhinal_thick, ventricles_norm]
            if rng.random() >= p_miss["mri"]:
                etiv = float(rng.normal(1480.0 + 95.0 * sex_male, 110.0))
                nwbv = float(np.clip(0.76 - 0.003 * (age0 + t - 65.0) - 0.022 * burden_t + rng.normal(0.0, 0.012), 0.62, 0.85))
                asf = float(1755.0 / etiv)
                hippo = float(np.clip(0.0052 - 0.00045 * burden_t - 0.00018 * amyloid_tau_drive + rng.normal(0.0, 0.00025), 0.0028, 0.0068))
                ento = float(np.clip(3.45 - 0.28 * burden_t + rng.normal(0.0, 0.16), 2.0, 4.3))
                vent = float(np.clip(0.022 + 0.0065 * burden_t + 0.003 * vascular_drive + rng.normal(0.0, 0.003), 0.008, 0.065))
                feats["mri"][v_idx] = np.array([nwbv, etiv, asf, hippo, ento, vent], dtype=np.float32)
                f_masks["mri"][v_idx] = 1.0

            # 2. Fluid biomarkers: [ptau217, abeta42_40, nfl, gfap]
            if rng.random() >= p_miss["fluid"]:
                ptau = float(np.clip(0.35 + 0.28 * amyloid_tau_drive + 0.16 * burden_t + rng.normal(0.0, 0.12), 0.05, 2.5))
                abeta = float(np.clip(0.095 - 0.014 * amyloid_tau_drive - 0.006 * burden_t + rng.normal(0.0, 0.008), 0.04, 0.14))
                nfl = float(np.clip(18.0 + 5.8 * burden_t + 4.2 * vascular_drive + rng.normal(0.0, 3.2), 5.0, 85.0))
                gfap = float(np.clip(115.0 + 38.0 * amyloid_tau_drive + 24.0 * burden_t + rng.normal(0.0, 18.0), 35.0, 420.0))
                feats["fluid"][v_idx] = np.array([ptau, abeta, nfl, gfap], dtype=np.float32)
                f_masks["fluid"][v_idx] = 1.0

            # 3. Genetics: [apoe_e4_count, prs_zscore]
            if has_genetics:
                feats["genetics"][v_idx] = np.array([apoe4, prs], dtype=np.float32)
                f_masks["genetics"][v_idx] = 1.0

            # 4. Cognitive: [mmse_norm, cdr_sb_early, memory_delayed_z, exec_fluency_z]
            # Includes realistic low-literacy measurement penalty on raw MMSE/fluency!
            if rng.random() >= p_miss["cognitive"]:
                literacy_bias = -2.4 * max(0.0, (8.0 - educ) / 8.0)
                mmse = float(np.clip(28.6 - 1.85 * max(0.0, burden_t) + literacy_bias + rng.normal(0.0, 1.1), 14.0, 30.0))
                cdr_sb = float(np.clip(0.5 + 0.75 * max(0.0, burden_t) + rng.normal(0.0, 0.35), 0.0, 4.5))
                mem_z = float(-0.65 * burden_t - 0.25 * amyloid_tau_drive + 0.15 * cognitive_reserve + rng.normal(0.0, 0.45))
                exec_z = float(-0.55 * burden_t - 0.35 * vascular_drive + 0.22 * (educ - 10.0) / 5.0 + rng.normal(0.0, 0.45))
                feats["cognitive"][v_idx] = np.array([mmse, cdr_sb, mem_z, exec_z], dtype=np.float32)
                f_masks["cognitive"][v_idx] = 1.0

            # 5. Vascular & Socio-Demo: [age, sex_male, educ, ses, htn, dm]
            feats["vascular_demo"][v_idx] = np.array([age0 + float(t), sex_male, educ, ses, htn, dm], dtype=np.float32)
            f_masks["vascular_demo"][v_idx] = 1.0

        m_masks = {m: (f_masks[m].sum(axis=-1) > 0).astype(np.float32) for m in MODALITY_ORDER}

        if educ <= 8.0:
            edu_stratum = "low_edu"
        elif educ <= 14.0:
            edu_stratum = "mid_edu"
        else:
            edu_stratum = "high_edu"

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
                metadata={"educ": educ, "baseline_age": age0, "prob_conv": prob_conv},
            )
        )

    return trajectories
