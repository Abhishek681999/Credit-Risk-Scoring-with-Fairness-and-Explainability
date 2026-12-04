"""Interactive dashboard for the borrower delinquency and fairness study.

Run from the project folder:

    streamlit run dashboard.py
"""

from pathlib import Path
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pipeline_utils import load_settings, logit_feature, prepare, remove_kaggle_index
from project_config import AGE_GROUPS, OUTPUTS, TARGET

ROOT = Path(__file__).resolve().parent

MODELS = ("logistic_regression", "random_forest", "xgboost", "lightgbm", "ann")
MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "ann": "Neural network",
}
FEATURE_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit utilization",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30–59 days late",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines and loans",
    "NumberOfTimes90DaysLate": "Times 90 days late",
    "NumberRealEstateLoansOrLines": "Real estate loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60–89 days late",
    "NumberOfDependents": "Dependents",
    "MonthlyIncome_missing": "Income was missing",
    "NumberOfDependents_missing": "Dependents were missing",
    "RevolvingUtilizationOfUnsecuredLines_above_cap": "Utilization was capped",
    "DebtRatio_above_cap": "Debt ratio was capped",
}
RAW_FIELDS = (
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)
OPTIONAL_MISSING = {"MonthlyIncome", "NumberOfDependents"}
COUNT_FIELDS = {
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
}

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#9a9a9a"
INK = "#191919"

st.set_page_config(
    page_title="Credit Risk Scoring | Fairness Audit",
    page_icon="📊",
    layout="wide",
)
st.markdown(
    "<style>.block-container {max-width: 1150px; padding-top: 2.5rem;}</style>",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Data, scoring and metrics
# ----------------------------------------------------------------------

@st.cache_data
def read_table(path_string):
    return pd.read_csv(path_string)


@st.cache_data
def feature_list():
    path = OUTPUTS / "models" / "features.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_and_calibrator(model_name):
    model_path = OUTPUTS / "models" / f"{model_name}.joblib"
    calibrator_path = OUTPUTS / "evaluation" / f"{model_name}_calibrator.joblib"
    if not model_path.exists() or not calibrator_path.exists():
        raise FileNotFoundError(
            f"Missing model or calibrator for {model_name}. "
            "Run 03_train_models.py and 04_evaluate_policies.py."
        )
    return joblib.load(model_path), joblib.load(calibrator_path)


def validate_inputs(frame):
    """Validate the original applicant fields before preprocessing."""
    missing_columns = [column for column in RAW_FIELDS if column not in frame.columns]
    if missing_columns:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing_columns))
    if frame.empty:
        raise ValueError("The CSV has no applicant rows.")
    if len(frame) > 200_000:
        raise ValueError("Upload at most 200,000 rows at a time.")

    clean = frame.copy()
    for column in RAW_FIELDS:
        original = clean[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_text = original.notna() & converted.isna()
        if invalid_text.any():
            raise ValueError(
                f"{column} has non-numeric values in {int(invalid_text.sum())} row(s)."
            )
        clean[column] = converted
        if column not in OPTIONAL_MISSING and converted.isna().any():
            raise ValueError(f"{column} has missing values.")
        non_missing = converted.dropna()
        if not np.isfinite(non_missing.to_numpy()).all():
            raise ValueError(f"{column} contains infinity.")
        if (non_missing < 0).any():
            raise ValueError(f"{column} contains negative values.")
        if column in COUNT_FIELDS and (non_missing % 1 != 0).any():
            raise ValueError(f"{column} must contain whole numbers.")
    if (clean["age"] <= 0).any():
        raise ValueError("Age must be greater than zero.")
    return clean


def score_applicants(frame, model_name):
    """Apply saved preprocessing, model, and calibration."""
    clean = validate_inputs(frame)
    processed = prepare(clean, load_settings())
    features = feature_list()
    X = processed[features]
    if X.isna().any().any():
        raise ValueError("Missing model inputs remain after preprocessing.")
    model, calibrator = load_model_and_calibrator(model_name)
    raw_scores = model.predict_proba(X)[:, 1]
    calibrated_scores = calibrator.predict_proba(logit_feature(raw_scores))[:, 1]
    if not np.isfinite(calibrated_scores).all():
        raise ValueError("The model returned invalid scores.")
    return raw_scores, calibrated_scores, processed["age_group"].to_numpy()


def decision_metrics(y, scores, threshold, fn_cost):
    flagged = scores >= threshold
    false_positives = int(np.sum((y == 0) & flagged))
    false_negatives = int(np.sum((y == 1) & ~flagged))
    true_positives = int(np.sum((y == 1) & flagged))
    return {
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_positives": true_positives,
        "flag_rate": float(flagged.mean()),
        "cost_per_1000": 1000 * (false_positives + fn_cost * false_negatives) / len(y),
    }


def age_metrics(y, scores, groups, threshold):
    flagged = scores >= threshold
    rows = []
    for age_group in AGE_GROUPS:
        mask = groups == age_group
        actual = y[mask]
        predicted = flagged[mask]
        negatives = actual == 0
        positives = actual == 1
        rows.append(
            {
                "age_group": age_group,
                "applicants": int(mask.sum()),
                "observed_default_rate": float(actual.mean()),
                "flag_rate": float(predicted.mean()),
                "false_positive_rate": float(predicted[negatives].mean()),
                "true_positive_rate": float(predicted[positives].mean()),
            }
        )
    table = pd.DataFrame(rows)
    dp_difference = table["flag_rate"].max() - table["flag_rate"].min()
    eo_difference = max(
        table["false_positive_rate"].max() - table["false_positive_rate"].min(),
        table["true_positive_rate"].max() - table["true_positive_rate"].min(),
    )
    return table, dp_difference, eo_difference


# ----------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------

def styled(chart):
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
            gridColor="#ececec", domainColor="#c9c9c9", tickColor="#c9c9c9",
        )
        .configure_title(fontSize=14, anchor="start", offset=10)
        .configure_legend(orient="top", title=None, labelFontSize=12)
    )


def show_chart(chart):
    st.altair_chart(styled(chart), width="stretch", theme=None)


def bar_chart(data, category, value, title, fmt, order=None):
    """Horizontal bars with the value written at the end of each bar."""
    low = min(0.0, float(data[value].min()))
    high = float(data[value].max()) * 1.18
    base = alt.Chart(data).encode(
        y=alt.Y(f"{category}:N", sort=order or "-x", title=None,
                axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{value}:Q", title=None, scale=alt.Scale(domain=[low, high]),
                axis=alt.Axis(format=fmt, tickCount=5)),
        tooltip=[alt.Tooltip(f"{category}:N", title="Item"),
                 alt.Tooltip(f"{value}:Q", title=title, format=fmt)],
    )
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=18)
    labels = base.mark_text(align="left", dx=6, color=INK).encode(
        text=alt.Text(f"{value}:Q", format=fmt)
    )
    return (bars + labels).properties(title=title, height=len(data) * 34 + 80)


def show_image(path, caption=None):
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chart not found: {path}")


def percent(label, help_text=None):
    return st.column_config.NumberColumn(label, format="percent", help=help_text)


def decimal(label, places=3):
    return st.column_config.NumberColumn(label, format=f"%.{places}f")


def show_table(frame, column_config=None):
    st.dataframe(frame, column_config=column_config, hide_index=True, width="stretch")


# ----------------------------------------------------------------------
# Load saved results
# ----------------------------------------------------------------------

required_files = [
    OUTPUTS / "evaluation" / "all5_summary.csv",
    OUTPUTS / "evaluation" / "calibrated_validation_predictions.csv",
    OUTPUTS / "models" / "features.json",
    ROOT / "data" / "processed" / "preprocessing_settings.json",
]
missing_files = [str(path) for path in required_files if not path.exists()]
if missing_files:
    st.error(
        "Project outputs are missing. Run the training and evaluation scripts first:\n\n"
        + "\n".join(missing_files)
    )
    st.stop()

summary = read_table(str(OUTPUTS / "evaluation" / "all5_summary.csv"))
summary["name"] = summary["model"].map(MODEL_NAMES)
validation_scores = read_table(
    str(OUTPUTS / "evaluation" / "calibrated_validation_predictions.csv")
)
y_val = validation_scores["y_true"].to_numpy()
groups_val = validation_scores["age_group"].to_numpy()
mitigation_path = OUTPUTS / "mitigation" / "comparison.csv"
mitigation = read_table(str(mitigation_path)) if mitigation_path.exists() else None
test_dir = OUTPUTS / "test"
has_test = (test_dir / "summary.csv").exists() and (test_dir / "mitigation.csv").exists()
test_summary = read_table(str(test_dir / "summary.csv")) if has_test else None
test_mitigation = read_table(str(test_dir / "mitigation.csv")) if has_test else None


def seed_average(table, model, column="eo_difference"):
    """The value before mitigation and the average over the mitigated seeds."""
    rows = table[table["model"] == model]
    before = rows.loc[rows["method"] == "baseline_cost_10_to_1", column].iloc[0]
    after = rows.loc[rows["method"].str.startswith("mitigated_seed_"), column].mean()
    return before, after


# ----------------------------------------------------------------------
# Sidebar and header
# ----------------------------------------------------------------------

st.sidebar.header("Settings")
selected_model = st.sidebar.selectbox(
    "Model", MODELS, index=MODELS.index("lightgbm"), format_func=MODEL_NAMES.get
)
model_name = MODEL_NAMES[selected_model]
fn_cost = st.sidebar.slider(
    "How costly is a missed default?",
    min_value=1, max_value=30, value=10,
    help="Compared with one unnecessary review. 10 means ten times as costly.",
)
theoretical_threshold = 1 / (fn_cost + 1)
manual_threshold = st.sidebar.checkbox("Set the cutoff myself")
if manual_threshold:
    threshold = st.sidebar.slider(
        "Default probability cutoff",
        min_value=0.01, max_value=0.50,
        value=float(round(theoretical_threshold, 3)), step=0.001,
    )
else:
    threshold = theoretical_threshold
st.sidebar.metric("Review cutoff", f"{threshold:.2%}", border=True)
st.sidebar.caption(
    "Applicants at or above the cutoff are flagged for review. "
    "The costs are assumptions; the dataset supplies none."
)

scores = validation_scores[f"{selected_model}_calibrated"].to_numpy()

st.title("Credit Risk Scoring with Fairness Audit")
st.caption(
    "Who is likely to be seriously late on credit within two years, and do the "
    "model's mistakes differ by age? Historical demonstration, not a lending decision."
)

overview, data_tab, models_tab, fairness_tab, explain_tab, score_tab = st.tabs(
    ["Overview", "Data", "Models", "Cutoff & fairness", "Explainability", "Score an applicant"]
)


# ----------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------

with overview:
    chosen = summary.set_index("model").loc["lightgbm"]
    final = test_summary.set_index("model").loc["lightgbm"] if has_test else chosen
    rows_used = "held-out test" if has_test else "validation"
    st.markdown(f"**LightGBM on the {rows_used} applicants**")
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{final['roc_auc']:.3f}", border=True,
             help="How well the model ranks risky above safe applicants. 0.5 is random.")
    b.metric("Average precision", f"{final['average_precision']:.3f}", border=True,
             help=f"Random ranking would score about {y_val.mean():.3f}, the default rate.")
    c.metric("Brier score", f"{final['calibrated_brier']:.4f}", border=True,
             help="Error of the calibrated probabilities. Lower is better.")
    d.metric("Default rate", f"{y_val.mean():.2%}", border=True,
             help="The same in training, validation and test.")

    by_age_path = test_dir / "by_age.csv"
    if has_test and by_age_path.exists():
        ages = read_table(str(by_age_path))
        ages = ages[ages["model"] == "lightgbm"]
        series = {
            "observed_default_rate": "Actually defaulted",
            "default_flag_rate": "Flagged for review",
        }
        long = ages.melt(
            id_vars="age_group", value_vars=list(series),
            var_name="measure", value_name="share",
        )
        long["measure"] = long["measure"].map(series)
        order = list(series.values())
        base = alt.Chart(long).encode(
            x=alt.X("age_group:N", sort=list(AGE_GROUPS), title=None,
                    axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("measure:N", sort=order),
            y=alt.Y("share:Q", title="Share of applicants",
                    scale=alt.Scale(domain=[0, float(long["share"].max()) * 1.15]),
                    axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("age_group:N", title="Age"),
                     alt.Tooltip("measure:N", title="Measure"),
                     alt.Tooltip("share:Q", title="Share", format=".1%")],
        )
        bars = base.mark_bar(cornerRadiusEnd=4).encode(
            color=alt.Color("measure:N", sort=order,
                            scale=alt.Scale(domain=order, range=[BLUE, ORANGE])),
        )
        labels = base.mark_text(dy=-8, color=INK).encode(
            text=alt.Text("share:Q", format=".1%")
        )
        show_chart((bars + labels).properties(
            title="Who gets flagged, by age (held-out test)", height=320,
        ))
        st.caption(
            "Younger applicants default more often, and are flagged for review much more often."
        )

    if has_test:
        measures = {
            "roc_auc": "ROC-AUC",
            "average_precision": "Average precision",
            "calibrated_brier": "Brier score",
            "cost_per_1000": "Cost per 1,000",
            "dp_difference": "Demographic parity difference",
            "eo_difference": "Equalized odds difference",
        }
        comparison = pd.DataFrame({
            "Measure": list(measures.values()),
            "Validation": [f"{chosen[key]:.1f}" if key == "cost_per_1000" else f"{chosen[key]:.4f}" for key in measures],
            "Held-out test": [f"{final[key]:.1f}" if key == "cost_per_1000" else f"{final[key]:.4f}" for key in measures],
        })
        show_table(comparison)
        st.caption(
            "Model, calibration and cutoff were chosen on validation; the test rows were "
            "scored afterwards."
        )
    else:
        st.info("Run 09_final_test.py to show the held-out test results.")

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("What was done")
        st.markdown(
            "1. Split 150,000 records into train, validation and test\n"
            "2. Compared five models\n"
            "3. Calibrated their probabilities\n"
            "4. Chose a review cutoff from assumed costs\n"
            "5. Compared errors across age groups\n"
            "6. Tried a fairness fix and explained the scores\n"
            "7. Checked the results on held-out test applicants"
        )
    with right.container(border=True):
        st.subheader("What was found")
        findings = ["LightGBM and XGBoost are nearly tied; LightGBM led on validation."]
        if has_test:
            findings.append(
                f"Average precision was {chosen['average_precision']:.3f} on validation and "
                f"{final['average_precision']:.3f} on test."
            )
            before, after = seed_average(test_mitigation, "lightgbm")
            findings.append(
                f"On the test rows, a fairness fix cut the equalized odds gap from {before:.3f} "
                f"to {after:.3f} on average, with more false alarms."
            )
        findings.append("The test rows come from the same dataset, not a new source or period.")
        st.markdown("\n".join(f"- {item}" for item in findings))


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

with data_tab:
    raw_path = ROOT / "data" / "cs-training.csv"
    if raw_path.exists():
        raw = remove_kaggle_index(read_table(str(raw_path)))
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{len(raw):,}", border=True)
        b.metric("Missing income", f"{raw['MonthlyIncome'].isna().mean():.2%}", border=True)
        c.metric("Missing dependents", f"{raw['NumberOfDependents'].isna().mean():.2%}",
                 border=True)
        d.metric("Duplicate rows kept", f"{raw.duplicated().sum():,}", border=True)
        st.caption(
            f"Rows with an age of zero or less, removed before training: "
            f"{(raw['age'] <= 0).sum():,}."
        )
        left, right = st.columns(2)
        counts = (
            raw[TARGET].value_counts(normalize=True)
            .rename(index={0: "No default", 1: "Default"})
            .rename_axis("outcome").reset_index(name="share")
        )
        with left:
            show_chart(bar_chart(counts, "outcome", "share", "Share of applicants", ".1%"))
        age_summary_path = OUTPUTS / "eda" / "age_summary.csv"
        if age_summary_path.exists():
            by_age = read_table(str(age_summary_path)).copy()
            by_age["rate"] = by_age["default_rate"] / 100
            with right:
                show_chart(bar_chart(by_age, "age_group", "rate", "Default rate by age",
                                     ".1%", order=list(AGE_GROUPS)))
    else:
        st.info("Place cs-training.csv in data/ to show raw-data counts.")
    for filename, title in (
        ("02_feature_distributions.png", "Feature distributions"),
        ("03_correlation_heatmap.png", "Correlation heatmap"),
    ):
        with st.expander(title):
            show_image(OUTPUTS / "eda" / filename)


# ----------------------------------------------------------------------
# Models and calibration
# ----------------------------------------------------------------------

with models_tab:
    st.subheader(f"Five models on the same {len(y_val):,} validation applicants")
    left, right = st.columns(2)
    with left:
        show_chart(bar_chart(summary, "name", "average_precision",
                             "Average precision (higher is better)", ".3f"))
    with right:
        show_chart(bar_chart(summary, "name", "roc_auc", "ROC-AUC (higher is better)", ".3f"))
    show_table(
        summary[["name", "roc_auc", "average_precision", "raw_brier",
                 "calibrated_brier", "cost_per_1000"]],
        {
            "name": "Model",
            "roc_auc": decimal("ROC-AUC", 4),
            "average_precision": decimal("Average precision", 4),
            "raw_brier": decimal("Brier, raw", 4),
            "calibrated_brier": decimal("Brier, calibrated", 4),
            "cost_per_1000": decimal("Cost per 1,000", 1),
        },
    )
    st.caption("Cost uses a 10:1 error-cost ratio and a 9.09% cutoff.")

    st.subheader(f"Can {model_name}'s probabilities be believed?")
    ranked = pd.Series(scores).rank(method="first")
    bins = (
        pd.DataFrame({"predicted": scores, "observed": y_val,
                      "bin": pd.qcut(ranked, 10, labels=False)})
        .groupby("bin", as_index=False)[["predicted", "observed"]].mean()
    )
    top = float(bins[["predicted", "observed"]].max().max()) * 1.08
    scale = alt.Scale(domain=[0, top])
    diagonal = (
        alt.Chart(pd.DataFrame({"predicted": [0, top], "observed": [0, top]}))
        .mark_line(color=GREY, strokeDash=[5, 4])
        .encode(x=alt.X("predicted:Q", scale=scale), y=alt.Y("observed:Q", scale=scale))
    )
    curve = (
        alt.Chart(bins)
        .mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=BLUE))
        .encode(
            x=alt.X("predicted:Q", scale=scale, title="Predicted default probability",
                    axis=alt.Axis(format="%", tickCount=8)),
            y=alt.Y("observed:Q", scale=scale, title="Observed default rate",
                    axis=alt.Axis(format="%", tickCount=8)),
            tooltip=[alt.Tooltip("predicted:Q", format=".2%", title="Predicted"),
                     alt.Tooltip("observed:Q", format=".2%", title="Observed")],
        )
    )
    left, right = st.columns([3, 2])
    with left:
        show_chart((diagonal + curve).properties(height=320))
        st.caption("Ten equal-sized groups. Points on the dashed line are perfectly calibrated.")
    with right:
        group_rows = [
            {"age_group": group,
             "predicted": scores[groups_val == group].mean(),
             "observed": y_val[groups_val == group].mean()}
            for group in AGE_GROUPS
        ]
        st.markdown("**By age group**")
        show_table(
            pd.DataFrame(group_rows),
            {"age_group": "Age", "predicted": percent("Predicted"),
             "observed": percent("Observed")},
        )
        st.caption("Good calibration overall can still hide differences between groups.")


# ----------------------------------------------------------------------
# Cutoff and fairness
# ----------------------------------------------------------------------

with fairness_tab:
    st.subheader(f"{model_name} at a {threshold:.2%} cutoff")
    results = decision_metrics(y_val, scores, threshold, fn_cost)
    a, b, c, d = st.columns(4)
    a.metric("Flagged for review", f"{results['flag_rate']:.2%}", border=True)
    b.metric("False alarms", f"{results['false_positives']:,}", border=True,
             help="Flagged, but did not default.")
    c.metric("Missed defaults", f"{results['false_negatives']:,}", border=True)
    d.metric("Cost per 1,000", f"{results['cost_per_1000']:.1f}", border=True,
             help="Assumed cost units, not money.")

    cutoffs = np.linspace(0.01, 0.50, 99)
    cost_curve = pd.DataFrame({
        "cutoff": cutoffs,
        "cost": [decision_metrics(y_val, scores, cutoff, fn_cost)["cost_per_1000"]
                 for cutoff in cutoffs],
    })
    line = alt.Chart(cost_curve).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("cutoff:Q", title="Cutoff", axis=alt.Axis(format="%", tickCount=8)),
        y=alt.Y("cost:Q", title="Cost per 1,000 applicants", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("cutoff:Q", format=".1%", title="Cutoff"),
                 alt.Tooltip("cost:Q", format=".1f", title="Cost per 1,000")],
    )
    marker = alt.Chart(pd.DataFrame({"cutoff": [threshold]})).mark_rule(
        color=ORANGE, strokeWidth=2, strokeDash=[5, 4]
    ).encode(x="cutoff:Q")
    show_chart((line + marker).properties(title="Cost at each cutoff", height=260))
    st.caption("The dashed line is the current cutoff.")

    st.subheader("Do mistakes differ by age?")
    group_table, dp_gap, eo_gap = age_metrics(y_val, scores, groups_val, threshold)
    a, b = st.columns(2)
    a.metric("Demographic parity difference", f"{dp_gap:.3f}", border=True,
             help="Largest gap between age groups in the share flagged. 0 means no gap.")
    b.metric("Equalized odds difference", f"{eo_gap:.3f}", border=True,
             help="Largest gap between age groups in false alarms or caught defaults.")
    left, right = st.columns(2)
    with left:
        show_chart(bar_chart(group_table, "age_group", "false_positive_rate",
                             "False alarm rate", ".1%", order=list(AGE_GROUPS)))
    with right:
        show_chart(bar_chart(group_table, "age_group", "true_positive_rate",
                             "Share of defaults caught", ".1%", order=list(AGE_GROUPS)))
    show_table(
        group_table,
        {
            "age_group": "Age",
            "applicants": st.column_config.NumberColumn("Applicants", format="localized"),
            "observed_default_rate": percent("Default rate"),
            "flag_rate": percent("Flagged"),
            "false_positive_rate": percent("False alarm rate"),
            "true_positive_rate": percent("Defaults caught"),
        },
    )
    st.caption(
        "Age is not a model input; it is kept only for this audit. "
        f"The under-25 group has just {(groups_val == 'Under 25').sum():,} applicants."
    )

    st.subheader("Can the gap be reduced?")
    if mitigation is None:
        st.info("Run 06_mitigation.py to show mitigation results.")
    else:
        is_seed = mitigation["method"].str.startswith("mitigated_seed_")
        before = mitigation[mitigation["method"] == "baseline_cost_10_to_1"]
        after = mitigation[is_seed].groupby("model", as_index=False).agg(
            eo_difference=("eo_difference", "mean"),
            low=("eo_difference", "min"),
            high=("eo_difference", "max"),
        )
        compare = pd.concat([
            before[["model", "eo_difference"]].assign(policy="Before"),
            after.assign(policy="After (3-seed average)"),
        ])
        compare["name"] = compare["model"].map(MODEL_NAMES)
        policies = ["Before", "After (3-seed average)"]
        base = alt.Chart(compare).encode(
            x=alt.X("name:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("policy:N", sort=policies),
        )
        bars = base.mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("eo_difference:Q", title="Equalized odds difference"),
            color=alt.Color("policy:N", sort=policies,
                            scale=alt.Scale(domain=policies, range=[BLUE, ORANGE])),
            tooltip=[alt.Tooltip("name:N", title="Model"),
                     alt.Tooltip("policy:N", title="Policy"),
                     alt.Tooltip("eo_difference:Q", title="Gap", format=".3f"),
                     alt.Tooltip("low:Q", title="Lowest seed", format=".3f"),
                     alt.Tooltip("high:Q", title="Highest seed", format=".3f")],
        )
        spread = base.mark_rule(color=INK, strokeWidth=1.5).encode(y="low:Q", y2="high:Q")
        labels = base.mark_text(dx=-18, dy=-7, color=INK).encode(
            y="eo_difference:Q", text=alt.Text("eo_difference:Q", format=".3f")
        )
        show_chart((bars + spread + labels).properties(height=300))
        st.caption(
            "Lower is fairer. The black line shows the range across seeds. Fitted on 15,000 "
            "validation rows and measured on the other 15,000, at a 10:1 cost ratio; "
            "the sidebar does not change this section."
        )
        if has_test:
            st.markdown("**Same fix on the held-out test**")
            held_out = []
            for key in ("lightgbm", "xgboost", "ann"):
                eo_before, eo_after = seed_average(test_mitigation, key)
                cost_before, cost_after = seed_average(test_mitigation, key, "cost_per_1000")
                held_out.append({
                    "Model": MODEL_NAMES[key], "Gap before": eo_before, "Gap after": eo_after,
                    "Cost before": cost_before, "Cost after": cost_after,
                })
            show_table(
                pd.DataFrame(held_out),
                {"Gap before": decimal("Gap before"), "Gap after": decimal("Gap after"),
                 "Cost before": decimal("Cost before", 1), "Cost after": decimal("Cost after", 1)},
            )
            st.caption(
                "Fitted on all validation rows and measured on the test rows. "
                "Gap is the equalized odds difference."
            )
        table = mitigation.copy()
        table["model"] = table["model"].map(MODEL_NAMES)
        table["method"] = table["method"].str.replace(
            "baseline_cost_10_to_1", "Before"
        ).str.replace("mitigated_seed_", "After, seed ")
        with st.expander("Results for every seed"):
            show_table(
                table[["model", "method", "false_positives", "false_negatives",
                       "cost_per_1000", "dp_difference", "eo_difference"]],
                {
                    "model": "Model",
                    "method": "Policy",
                    "false_positives": "False alarms",
                    "false_negatives": "Missed defaults",
                    "cost_per_1000": decimal("Cost per 1,000", 1),
                    "dp_difference": decimal("Demographic parity diff."),
                    "eo_difference": decimal("Equalized odds diff."),
                },
            )


# ----------------------------------------------------------------------
# Explainability
# ----------------------------------------------------------------------

with explain_tab:
    importance_path = OUTPUTS / "explainability" / "five_model_permutation_importance.csv"
    if importance_path.exists():
        st.subheader(f"What matters most to {model_name}?")
        importance = read_table(str(importance_path))
        top_features = (
            importance[importance["model"] == selected_model]
            .nlargest(8, "ap_drop_mean")
            .copy()
        )
        top_features["label"] = top_features["feature"].map(FEATURE_NAMES)
        show_chart(bar_chart(top_features, "label", "ap_drop_mean",
                             "Drop in average precision when the input is shuffled", ".3f"))

    st.subheader("How inputs push individual scores")
    left, right = st.columns(2)
    explained_model = left.selectbox(
        "Tree model", ("lightgbm", "xgboost"), format_func=MODEL_NAMES.get
    )
    example = right.selectbox(
        "Example applicant",
        ("true_positive", "false_positive", "false_negative"),
        format_func={
            "true_positive": "Correctly flagged",
            "false_positive": "False alarm",
            "false_negative": "Missed default",
        }.get,
    )
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**All sampled applicants**")
        show_image(OUTPUTS / "explainability" / f"{explained_model}_shap_beeswarm.png")
        st.caption("Each dot is an applicant. Right raises the raw score, left lowers it.")
    with right.container(border=True):
        st.markdown("**The chosen applicant**")
        show_image(OUTPUTS / "explainability" / f"{explained_model}_{example}_waterfall.png")
        st.caption(
            "Examples were picked using LightGBM decisions. SHAP explains the raw score, "
            "not the calibrated probability."
        )


# ----------------------------------------------------------------------
# Individual and batch scoring
# ----------------------------------------------------------------------

with score_tab:
    st.subheader("Score one applicant")
    with st.form("applicant_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Applicant**")
            age = st.number_input("Age", min_value=1, max_value=120, value=40, step=1)
            monthly_income = st.number_input(
                "Monthly income", min_value=0.0, value=5400.0, step=100.0
            )
            income_missing = st.checkbox("Income unknown")
            dependents = st.number_input("Dependents", min_value=0, value=0, step=1)
            dependents_missing = st.checkbox("Dependents unknown")
        with col2:
            st.markdown("**Debt and credit**")
            utilization = st.number_input(
                "Credit utilization", min_value=0.0, value=0.20, step=0.01,
                help="0.20 means 20% of unsecured credit limits is in use.",
            )
            debt_ratio = st.number_input("Debt ratio", min_value=0.0, value=0.35, step=0.01)
            open_lines = st.number_input(
                "Open credit lines and loans", min_value=0, value=5, step=1
            )
            real_estate = st.number_input("Real estate loans", min_value=0, value=1, step=1)
        with col3:
            st.markdown("**Late payments**")
            late_30_59 = st.number_input("Times 30–59 days late", min_value=0, value=0, step=1)
            late_60_89 = st.number_input("Times 60–89 days late", min_value=0, value=0, step=1)
            late_90 = st.number_input("Times 90 days late", min_value=0, value=0, step=1)
        submitted = st.form_submit_button("Estimate default risk", type="primary")

    if submitted:
        st.session_state["applicant_input"] = {
            "RevolvingUtilizationOfUnsecuredLines": utilization,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": np.nan if income_missing else monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": np.nan if dependents_missing else dependents,
        }

    if "applicant_input" in st.session_state:
        try:
            applicant = pd.DataFrame([st.session_state["applicant_input"]])
            raw_score, calibrated, age_group = score_applicants(applicant, selected_model)
            score = float(calibrated[0])
            a, b, c = st.columns(3)
            a.metric("Default probability", f"{score:.2%}", border=True)
            b.metric("Review cutoff", f"{threshold:.2%}", border=True)
            c.metric("Age audit group", age_group[0], border=True)
            if score >= threshold:
                st.warning("Flagged for review under this illustrative policy.", icon="⚠️")
            else:
                st.success("Not flagged for review under this illustrative policy.", icon="✅")
            st.caption(
                f"{model_name}, calibrated. The raw model score before calibration "
                f"was {raw_score[0]:.2%}."
            )
        except (ValueError, FileNotFoundError, KeyError) as error:
            st.error(str(error))

    with st.expander("Score a CSV file of applicants"):
        st.write(
            "Upload `cs-test.csv` or another CSV with the same ten input columns. "
            "MonthlyIncome and NumberOfDependents may be blank. Extra ID or target "
            "columns are not used by the model."
        )
        with st.form("batch_form"):
            upload = st.file_uploader("Applicant CSV", type=["csv"])
            batch_submitted = st.form_submit_button("Score uploaded CSV")

        if batch_submitted:
            if upload is None:
                st.error("Choose a CSV file first.")
            else:
                try:
                    frame = pd.read_csv(upload)
                    _, calibrated, age_groups = score_applicants(frame, selected_model)
                    if "Id" in frame.columns:
                        ids = frame["Id"].to_numpy()
                    elif "Unnamed: 0" in frame.columns:
                        ids = frame["Unnamed: 0"].to_numpy()
                    else:
                        ids = np.arange(1, len(frame) + 1)
                    st.session_state["batch_scores"] = pd.DataFrame(
                        {"Id": ids, "calibrated_default_probability": calibrated,
                         "age_group": age_groups}
                    )
                    st.session_state["batch_model"] = selected_model
                except (ValueError, FileNotFoundError, KeyError) as error:
                    st.error(str(error))

        if "batch_scores" in st.session_state:
            batch = st.session_state["batch_scores"].copy()
            batch["flagged_for_review"] = batch["calibrated_default_probability"] >= threshold
            st.write(
                f"**{len(batch):,} rows** scored with "
                f"**{MODEL_NAMES[st.session_state['batch_model']]}**. "
                "The flag column follows the current cutoff."
            )
            show_table(batch.head(100))
            st.download_button(
                "Download scored CSV",
                data=batch.to_csv(index=False).encode("utf-8"),
                file_name="credit_risk_scored_applicants.csv",
                mime="text/csv",
            )
