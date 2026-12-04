"""Print a compact human-readable summary of outputs/results/benchmark_summary.json."""

import json
from pathlib import Path

d = json.loads(Path("outputs/results/benchmark_summary.json").read_text(encoding="utf-8"))


def show_cv(title, cv):
    print("==", title)
    for k, v in cv.items():
        print(
            f"{k:50s} AUROC {v['auroc']:.3f} fold {v['auroc_fold_mean']:.3f}+-{v['auroc_fold_sd']:.3f} "
            f"ECE {v['ece']:.3f} Brier {v['brier']:.3f} p={v.get('delong_p_vs_full')} params={v['trainable_params']}"
        )


p1 = d["part_1_real_clinical_oasis2"]
p2 = d["part_2_controlled_5modality_simulation"]
show_cv("OASIS-2 real", p1["equal_budget_5fold_cv_and_ablations"])
show_cv("5-modality simulation", p2["equal_budget_5fold_cv_and_6_ablations"])

for name, block in [("OASIS-2 missingness", p1), ("Sim missingness", p2)]:
    print("==", name)
    for k, v in block["missing_modality_grid_0_30_50_70_90"].items():
        print(f"{k:34s}", [(r.replace("miss_", ""), v[r]["mean"]) for r in v])

for name, block, sub in [
    ("OASIS-2 conformal", p1, "repeated_conformal_fairness_10_splits"),
    ("Sim conformal", p2, "repeated_conformal_literacy_fairness_10_splits"),
]:
    print("==", name)
    for k, v in block[sub].items():
        print(k)
        print("   ", {m: (v[m]["mean"], v[m]["sd"]) for m in v})

print("== Sequential VoI")
for k, v in p2["sequential_voi_biomarker_acquisition"].items():
    print(k, v)
