"""One final check on the held-out test rows.

Run this last, after every choice has been made on the validation rows.
Nothing is fitted on the test rows: the models and preprocessing come from
training, and the calibrators and fairness postprocessors from validation.
"""

import json

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from pipeline_utils import Float64ProbabilityAdapter, logit_feature
from project_config import (
    AGE_GROUPS,
    FN_COST,
    FP_COST,
    MODELS,
    OUTPUTS,
    POLICY_THRESHOLD,
    PROCESSED,
    TARGET,
)

ALL_MODELS = ("logistic_regression", "random_forest", "xgboost", "lightgbm", "ann")
SEEDS = (42, 43, 44)

out = OUTPUTS / "test"
out.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(PROCESSED / "validation.csv")
test = pd.read_csv(PROCESSED / "test.csv")
features = json.loads((OUTPUTS / "models" / "features.json").read_text())

y = test[TARGET].to_numpy()
groups = test["age_group"].to_numpy()


def policy_results(decisions):
    """Errors, illustrative cost and age gaps for one set of review flags."""
    _, fp, fn, _ = confusion_matrix(y, decisions, labels=[0, 1]).ravel()
    return {
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "default_flag_rate": float(decisions.mean()),
        "cost_per_1000": 1000 * (FP_COST * fp + FN_COST * fn) / len(y),
        "dp_difference": demographic_parity_difference(y, decisions, sensitive_features=groups),
        "eo_difference": equalized_odds_difference(y, decisions, sensitive_features=groups),
    }


summary_rows, age_rows = [], []
test_flags = {}

for name in ALL_MODELS:
    model = joblib.load(OUTPUTS / "models" / f"{name}.joblib")
    calibrator = joblib.load(OUTPUTS / "evaluation" / f"{name}_calibrator.joblib")

    raw = model.predict_proba(test[features])[:, 1]
    calibrated = calibrator.predict_proba(logit_feature(raw))[:, 1]
    decisions = (calibrated >= POLICY_THRESHOLD).astype(int)
    test_flags[name] = decisions

    summary_rows.append({
        "model": name,
        "applicants": len(y),
        "observed_default_rate": y.mean(),
        "roc_auc": roc_auc_score(y, raw),
        "average_precision": average_precision_score(y, raw),
        "calibrated_brier": brier_score_loss(y, calibrated),
        "calibrated_mean": calibrated.mean(),
        **policy_results(decisions),
    })

    for age_group in AGE_GROUPS:
        mask = groups == age_group
        actual, flagged = y[mask], decisions[mask]
        age_rows.append({
            "model": name,
            "age_group": age_group,
            "applicants": int(mask.sum()),
            "defaults": int(actual.sum()),
            "observed_default_rate": actual.mean(),
            "mean_predicted": calibrated[mask].mean(),
            "default_flag_rate": flagged.mean(),
            "false_positive_rate": flagged[actual == 0].mean(),
            "true_positive_rate": flagged[actual == 1].mean(),
        })

mitigation_rows = []

for name in MODELS:
    model = joblib.load(OUTPUTS / "models" / f"{name}.joblib")
    mitigation_rows.append({
        "model": name,
        "method": "baseline_cost_10_to_1",
        **policy_results(test_flags[name]),
    })

    # Same settings as 06_mitigation.py, fitted on all validation rows.
    postprocessor = ThresholdOptimizer(
        estimator=Float64ProbabilityAdapter(model),
        prefit=True,
        predict_method="predict_proba",
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
    )
    postprocessor.fit(
        validation[features],
        validation[TARGET],
        sensitive_features=validation["age_group"],
    )
    for seed in SEEDS:
        decisions = postprocessor.predict(
            test[features], sensitive_features=groups, random_state=seed
        ).astype(int)
        mitigation_rows.append({
            "model": name,
            "method": f"mitigated_seed_{seed}",
            **policy_results(decisions),
        })

summary = pd.DataFrame(summary_rows)
by_age = pd.DataFrame(age_rows)
mitigation = pd.DataFrame(mitigation_rows)

summary.to_csv(out / "summary.csv", index=False)
by_age.to_csv(out / "by_age.csv", index=False)
mitigation.to_csv(out / "mitigation.csv", index=False)

print(f"Test rows: {len(y):,}; observed default rate {np.mean(y):.4f}")
print("\n=== TEST RESULTS ===")
print(summary.round(4).to_string(index=False))
print("\n=== TEST AGE GROUPS ===")
print(by_age.round(4).to_string(index=False))
print("\n=== TEST MITIGATION ===")
print(mitigation.round(4).to_string(index=False))
print(f"\nSaved in {out}")
