# Q-NeuroFusion v2: Uncertainty-Aware Fleximodal Longitudinal Triage

An end-to-end PyTorch + PennyLane research framework for **asynchronous, missing-modality longitudinal cognitive decline prediction and subgroup-fair assistive triage**.

## Key Methodological Contributions
1. **Disentangled Missing-Modality Fusion (`src/models/encoders.py`, `src/models/fusion/cross_attn.py`):** Separates modality-shared (JSD-aligned) and modality-specific subspaces while substituting absent streams via a context-conditioned **Missing Modality Bank** + sparse Mixture-of-Experts (`DrFuse` / `Flex-MoE`-inspired), trained under curriculum modality dropout.
2. **Strictly Causal Continuous-Time Trajectory Modeling (`src/models/temporal/mtand_tcn.py`):** Pairs continuous timestamp embeddings ($\Delta t$-mTAND) with multi-scale dilated causal TCN blocks (`dilations=[1, 2, 4]`) to model irregular multi-year clinical visits with zero future leakage.
3. **Mondrian Conformal Assistive Triage (`src/uncertainty/conformal.py`, `src/uncertainty/triage_policy.py`):** Outputs finite-sample group-conditional prediction sets (`Routine Home Monitoring`, `Priority Referral`, or `ABSTAIN -> Order Low-Cost Blood Biomarker / Specialist Review`) guaranteeing $1 - \alpha$ coverage across education/literacy strata.
4. **First-Principles Cross-Modal Fusion Benchmark (`src/models/fusion/mps_tensor.py`, `vqc_circuit.py`, `quantum_diag.py`):** Benchmarks **Cross-Attention + MoE**, **Matrix Product State (MPS) Tensor Networks**, and **Local-Observable Shallow VQCs**, accompanied by empirical quantum kernel & barren-plateau concentration diagnostics (*Thanasilp et al., Nature Communications 2024*).

## Quick Start

```powershell
# 1. Run unit & methodological non-leakage tests
$env:PYTHONPATH = "."
.\.venv\Scripts\pytest.exe -v tests/test_pipeline.py

# 2. Run all 4 reproducible benchmarks & generate 300-DPI publication figures
.\.venv\Scripts\python.exe scripts/run_full_benchmark.py

# 3. Launch the interactive Assistive Triage & Explainability Web UI
.\.venv\Scripts\python.exe app/server.py
```

See [`docs/DUA_APPLICATION_GUIDE.md`](docs/DUA_APPLICATION_GUIDE.md) for drop-in harmonization with **NACC UDS**, **OASIS-3/4**, **ADNI/TADPOLE**, and **LASI-DAD Wave 1–2**.
