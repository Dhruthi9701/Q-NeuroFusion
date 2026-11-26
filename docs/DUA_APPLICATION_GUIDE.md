# Data Use Agreement (DUA) Quick-Submission Guide

Use your institutional email (`dhruthimsathish23cs@rnsit.ac.in`) and list an **RNSIT Faculty Supervisor** or **St. John's Research Institute Collaborator** as the supervising Principal Investigator (PI). Once approved, place downloaded CSVs into `data/raw/` and run `src.data.external_harmonizer.load_harmonized_csv(...)`.

---

## Copy-Paste Project Title & 180-Word Abstract (Ready for All 4 Portals)

* **Project Title:** *Uncertainty-Aware Fleximodal Longitudinal Fusion and Subgroup-Fair Conformal Triage for Early Cognitive Decline Prediction*
* **Project Summary / Abstract:**
  > Early identification of individuals with Mild Cognitive Impairment (MCI) at high risk of progressing to dementia is frequently hindered in real-world community settings by irregular clinical follow-up intervals, missing diagnostic modalities (such as absent MRI volumetrics or fluid biomarkers), and performance disparities across educational and demographic strata. In this non-commercial academic research project, we evaluate a missingness-aware longitudinal neural architecture that integrates pre-computed regional structural MRI volumetrics, blood/CSF biomarkers, APOE genotype, cardiometabolic history, and longitudinal cognitive assessments across irregularly sampled visits. We combine disentangled modality representations and continuous-time temporal attention with Mondrian group-conditional conformal prediction to construct calibrated prediction sets that automatically defer ambiguous cases to specialist review while guaranteeing uniform error coverage across educational and demographic subgroups. We also benchmark cross-modal attention against low-rank tensor networks and shallow variational quantum circuits in small-sample regimes, and evaluate cross-cohort domain adaptation between Western longitudinal cohorts and Indian aging populations. All analyses strictly adhere to participant de-identification and data security requirements.

---

## 1. NACC Uniform Data Set (UDS) — Fastest (~48–72 Hours)
* **Portal:** https://naccdata.org/requesting-data/submit-data-request
* **What to Request:** Standard Uniform Data Set (UDS) Quick Access File + Processed FreeSurfer MRI Volumetrics subset + CSF/Plasma Biomarker subset.
* **Cost:** Free for academic research.

## 2. OASIS-3 & OASIS-4 — Fast (~2–5 Business Days)
* **Portal:** https://www.oasis-brains.org/ (via NITRC / XNAT Central)
* **What to Download After Approval:** Download the **tabular CSV spreadsheets (~50 MB)** containing clinical `CDR`, psychometric batteries, `APOE`, and **pre-computed FreeSurfer regional volumetrics** (you do *not* need to download terabytes of raw NIfTI scans!).

## 3. ADNI / TADPOLE (`TADPOLE_D1_D2.csv`) — (~3–7 Business Days)
* **Portal:** https://adni.loni.usc.edu/data-samples/access-data/
* **Navigation After Login:** `Download -> Study Data -> Test Data -> Data for Challenges -> Tadpole Challenge Data` (`TADPOLE_D1_D2.csv`).

## 4. LASI-DAD Wave 1 & Wave 2 (Real Longitudinal Indian Cohort!) — (~1–2 Weeks)
* **Portal (Non-US / India Researchers):** **Alzheimer's Disease Data Initiative (ADDI) AD Workbench** — https://www.alzheimersdata.org/ad-workbench
* **Dataset to Request Inside AD Workbench:** *Harmonized Diagnostic Assessment of Dementia for the Longitudinal Aging Study in India (LASI-DAD) Wave 1 & Wave 2* (includes 4,638 Wave 2 participants and 1,181 longitudinal Wave 1 $\rightarrow$ 2 paired Indian subjects with Simoa plasma `p-tau181`, `Aβ42/40`, `NfL`, and `GFAP`).
