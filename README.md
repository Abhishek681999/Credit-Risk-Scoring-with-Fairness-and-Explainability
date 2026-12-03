# Credit Risk Scoring with Fairness and Explainability

Which borrowers are likely to be seriously delinquent within two years, and how do the model's errors differ across age groups?

This project cleans the data, compares five models, calibrates their probabilities, applies a cost-based review cutoff, audits age-group gaps, tries one fairness mitigation and explains individual scores. A Streamlit dashboard shows the results.

| Headline | Result on 30,000 validation applicants |
| --- | --- |
| Ranking quality (LightGBM) | ROC-AUC **0.8651**, average precision **0.4001** (default rate 0.0668) |
| Probability quality (LightGBM) | Brier score 0.1403 raw, **0.0489** after calibration |
| Fairness mitigation (15,000 assessment rows) | Equalized-odds difference **0.156 → 0.086** on average across three seeds, with more false positives |

It is a portfolio demonstration, not a lending-decision system.

## Data

The [Give Me Some Credit competition](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) asks for the probability that a borrower experiences serious delinquency within two years. The labeled `cs-training.csv` contains 150,000 rows, ten original predictors, and `SeriousDlqin2yrs`. The separate `cs-test.csv` has no public outcome labels; it can be scored for a Kaggle submission, but its scores are **not** local test-set performance evidence.

The initial data audit identified issues that affect both modeling and interpretation:

| Finding in the raw training file | Treatment |
| --- | --- |
| 139,974 non-defaults (93.32%) and 10,026 defaults (6.68%) | Stratified split; report ROC-AUC and average precision rather than accuracy alone |
| `MonthlyIncome` missing in 29,731 rows (19.82%) | Training-set median imputation and a missingness indicator |
| `NumberOfDependents` missing in 3,924 rows (2.62%) | Training-set mode imputation and a missingness indicator |
| One record has age 0 | Remove it before splitting |
| Maximum unsecured revolving utilization 50,708; maximum debt ratio 329,664 | Cap at the training-set 99.5th percentiles and retain above-cap indicators |
| 609 exactly duplicated rows | Retain and document rather than silently delete |

After removing the invalid-age row, the 80/20 split contains **119,999 training** and **30,000 validation** applicants. Income imputations, dependent imputations, and caps are learned only from training data. The resulting model input has 13 features. **Age is excluded from model inputs**, but age buckets are retained for the fairness audit. Other features may still carry age-related information.

## Models and probability calibration

Five models share the same split. Logistic regression is an interpretable baseline, random forest a further tree baseline, and XGBoost, LightGBM, and a small ANN expand the comparison. Because the positive class is rare, the boosted models used positive-class weighting. That helped address ranking imbalance but left their raw scores much higher than the observed default frequency.

| Model | ROC-AUC ↑ | Average precision ↑ | Calibrated Brier ↓ | Illustrative cost per 1,000 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8280 | 0.3261 | 0.0534 | 392.3 |
| Random forest | 0.8612 | 0.3857 | 0.0498 | 341.9 |
| XGBoost | **0.8652** | 0.3974 | 0.0491 | 333.7 |
| LightGBM | 0.8651 | **0.4001** | **0.0489** | **332.9** |
| ANN | 0.8570 | 0.3842 | 0.0497 | 346.4 |

The validation default prevalence is **0.0668**, also the reference average precision for a constant ranking. The boosted models' mean *raw* scores were around 0.32. The evaluation fitted sigmoid calibration on labeled validation predictions with **two-fold out-of-fold scoring**: every reported calibrated prediction came from a calibrator fitted without that row. A final calibrator trained on all labeled validation rows is stored for dashboard scoring. Calibrated mean predictions were about 0.067.

These are still **validation results, not a fresh external test**. The same labeled split helped compare models and study fairness. XGBoost and LightGBM are close enough that the project does not claim a universally best algorithm.

## Illustrative decision costs

The study assumes a missed default costs **ten units** and an unnecessary review costs **one unit**. With well-calibrated probabilities and constant error costs, the implied review cutoff is `1 / (10 + 1) = 0.0909`. At that cutoff, LightGBM produced **4,137 false positives**, **585 false negatives**, and **332.9 cost units per 1,000** applicants on the 30,000 validation rows.

Costs are **hypothetical units, not currency, expected credit loss, or bank-provided economics**. A false positive here means a non-defaulting person was *flagged for review*, not necessarily denied a loan. Changing the assumed ratio changes the comparison: LightGBM had the lowest measured cost at 5:1 and 10:1; XGBoost did at 20:1. The dashboard sidebar recalculates decisions for the chosen model and cost ratio.

![Illustrative cost versus cutoff](outputs/evaluation/cost_vs_threshold.png)

## Age-group fairness audit

With the calibrated LightGBM score and 9.09% review cutoff:

| Age group | Validation applicants | Observed default rate | Flagged for review | False-positive rate | True-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 25 | 427 | 11.48% | 28.34% | 22.22% | 75.51% |
| 25–59 | 19,922 | 8.41% | 22.72% | 18.13% | 72.72% |
| 60+ | 9,651 | 2.91% | 9.42% | 7.94% | 58.72% |

Fairlearn reports **demographic-parity difference 0.1892** and **equalized-odds difference 0.1679**. For these metrics, a difference of 0.10 represents a ten-percentage-point gap. Age groups have different observed outcome rates, and the under-25 sample is small; the gaps warrant investigation rather than a simple claim that a metric alone proves discrimination.

## Fairness mitigation

Fairlearn `ThresholdOptimizer` was fitted on one half of the validation rows and assessed on the other **15,000**. Its decisions are partly random, so it was run with three seeds. All rows below use the same assessment half:

| LightGBM policy | False positives | False negatives | Cost units / 1,000 | Demographic-parity difference | Equalized-odds difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 10:1 cutoff | 2,054 | 284 | 326.3 | 0.1903 | 0.1559 |
| Mitigated, seed 42 | 2,904 | 236 | 350.9 | 0.0429 | 0.0472 |
| Mitigated, seed 43 | 2,916 | 240 | 354.4 | 0.0420 | 0.1272 |
| Mitigated, seed 44 | 2,897 | 239 | 352.5 | 0.0427 | 0.0848 |
| **Mitigated, average** | **2,906** | **238** | **352.6** | **0.0426** | **0.0864** |

On average both gaps shrank, while false positives and illustrative cost increased. The demographic-parity result was steady across seeds; the equalized-odds result was not, ranging from 0.047 to 0.127. The under-25 assessment group has only **205** applicants, so a few changed decisions can move its rates noticeably. XGBoost averaged 0.061 and the ANN 0.063 on the same measure.

The postprocessor uses **randomized age-group-specific decisions** and optimizes a different objective (balanced accuracy) from the cost-based baseline. This is a trade-off demonstration, **not a proposed production policy**.

![Fairness mitigation comparison](outputs/mitigation/eo_before_after.png)

## Explanations and reliability

SHAP summary and waterfall plots describe the raw LightGBM and XGBoost model outputs for selected applicants. Prior late payments and revolving credit utilization are prominent. Common-sample permutation importance checks which inputs change average precision when shuffled. SHAP magnitude and permutation-based AP drop are **different quantities**.

The example cases include a true positive, a false positive with several prior late payments, and a defaulting person near the decision boundary whom LightGBM missed. A local explanation describes why a model assigned a score; it does **not** demonstrate that a feature caused the outcome. Dashboard decisions use the **calibrated** probability, while tree SHAP plots explain the **raw** model output.

![LightGBM SHAP summary](outputs/explainability/lightgbm_shap_beeswarm.png)

Overall calibrated mean predictions were near the observed 6.68% rate, but group reliability differed: among under-25 applicants, LightGBM predicted **9.65%** on average against **11.48%** observed; among applicants 60+, it predicted **3.87%** against **2.91%** observed. An overall mean near the target does not guarantee reliable subgroup probabilities.

![Borrower-risk reliability curves](outputs/reliability/reliability_curves.png)

## Run it

From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the files from the [competition page](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) into `data/`: `cs-training.csv`, and optionally `cs-test.csv` and `sampleEntry.csv` for a Kaggle submission. Raw data, model files and result tables are not stored in this repository.

Run the scripts in order, then start the dashboard:

```powershell
python 01_eda.py
python 02_prepare_data.py
python 03_train_models.py
python 04_evaluate_policies.py
python 05_make_submissions.py   # optional
python 06_mitigation.py
python 07_explainability.py
python 08_reliability_check.py
streamlit run dashboard.py
```

Training and explanation generation can take several minutes. Package versions can affect the exact numbers.

The dashboard has six tabs: Overview, Data, Models (with calibration), Cutoff & fairness, Explainability, and Score an applicant.

## Limits

- Give Me Some Credit is an old competition dataset, not current lending data.
- There is no separate untouched test set. The same validation split was used for model comparison, calibration and the fairness audit.
- The 10:1 error-cost ratio is an assumption, not bank-supplied economics.
- The dataset has age but no gender or other protected attributes. Removing age as an input does not remove proxies for it.
- The fairness result depends on the random seed and a small under-25 group.
- Nothing here is validated for live lending.

## Interview summary

> “On 150,000 Kaggle applicants, I handled missing values and outliers using training-only settings, compared five models, calibrated their probabilities and chose a review cutoff from assumed error costs. Then I audited errors by age group. A mitigation cut the equalized-odds gap from 0.156 to about 0.086 on average, at the price of more false alarms, and the result varied by seed.”
