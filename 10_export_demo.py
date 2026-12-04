"""Write the files the dashboard needs into demo/, so it can be hosted.

No applicant rows are copied: validation scores are stored as counts per
model, age group, outcome and narrow score band. Run this after 09.
"""

import json
import shutil

import joblib
import numpy as np
import pandas as pd

from pipeline_utils import remove_kaggle_index
from project_config import AGE_GROUPS, DATA, OUTPUTS, PROCESSED, TARGET

DEMO = OUTPUTS.parent / "demo"
MODELS = ("logistic_regression", "random_forest", "xgboost", "lightgbm", "ann")

# Every cutoff the dashboard can select is a band edge, so counting from the
# bands gives the same decisions as counting applicant by applicant.
EDGES = np.unique(np.round(np.concatenate([
    np.arange(0, 1001) / 1000,
    [1 / (cost + 1) for cost in range(1, 31)],
]), 12))

(DEMO / "models").mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(OUTPUTS / "evaluation" / "calibrated_validation_predictions.csv")
y = predictions["y_true"].to_numpy()
groups = predictions["age_group"].to_numpy()

counts, bins, ages = [], [], []
for name in MODELS:
    scores = predictions[f"{name}_calibrated"].to_numpy()
    band = np.clip(np.searchsorted(EDGES, scores, side="right") - 1, 0, len(EDGES) - 2)
    table = (
        pd.DataFrame({"age_group": groups, "y_true": y,
                      "score": (EDGES[band] + EDGES[band + 1]) / 2})
        .groupby(["age_group", "y_true", "score"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    table.insert(0, "model", name)
    counts.append(table)

    ranked = pd.Series(scores).rank(method="first")
    reliability = (
        pd.DataFrame({"predicted": scores, "observed": y,
                      "bin": pd.qcut(ranked, 10, labels=False)})
        .groupby("bin", as_index=False)[["predicted", "observed"]].mean()
    )
    reliability.insert(0, "model", name)
    bins.append(reliability)

    for group in AGE_GROUPS:
        mask = groups == group
        ages.append({"model": name, "age_group": group,
                     "predicted": scores[mask].mean(), "observed": y[mask].mean()})

    # Compressed copies keep the random forest small enough for GitHub.
    joblib.dump(joblib.load(OUTPUTS / "models" / f"{name}.joblib"),
                DEMO / "models" / f"{name}.joblib", compress=3)
    shutil.copyfile(OUTPUTS / "evaluation" / f"{name}_calibrator.joblib",
                    DEMO / "models" / f"{name}_calibrator.joblib")

pd.concat(counts).to_csv(DEMO / "score_counts.csv", index=False)
pd.concat(bins).to_csv(DEMO / "calibration_bins.csv", index=False)
pd.DataFrame(ages).to_csv(DEMO / "calibration_by_age.csv", index=False)

for source, target in (
    (OUTPUTS / "models" / "features.json", "features.json"),
    (PROCESSED / "preprocessing_settings.json", "preprocessing_settings.json"),
    (OUTPUTS / "evaluation" / "all5_summary.csv", "all5_summary.csv"),
    (OUTPUTS / "mitigation" / "comparison.csv", "mitigation.csv"),
    (OUTPUTS / "test" / "summary.csv", "test_summary.csv"),
    (OUTPUTS / "test" / "by_age.csv", "test_by_age.csv"),
    (OUTPUTS / "test" / "mitigation.csv", "test_mitigation.csv"),
    (OUTPUTS / "explainability" / "five_model_permutation_importance.csv",
     "permutation_importance.csv"),
    (OUTPUTS / "eda" / "age_summary.csv", "age_summary.csv"),
):
    shutil.copyfile(source, DEMO / target)

raw = remove_kaggle_index(pd.read_csv(DATA / "cs-training.csv"))
(DEMO / "data_summary.json").write_text(json.dumps({
    "rows": len(raw),
    "missing_income": float(raw["MonthlyIncome"].isna().mean()),
    "missing_dependents": float(raw["NumberOfDependents"].isna().mean()),
    "duplicate_rows": int(raw.duplicated().sum()),
    "invalid_ages": int((raw["age"] <= 0).sum()),
    "default_share": float(raw[TARGET].mean()),
}, indent=2), encoding="utf-8")

size = sum(path.stat().st_size for path in DEMO.rglob("*") if path.is_file())
print(f"Demo files written to {DEMO} ({size / 1_048_576:.1f} MB)")
