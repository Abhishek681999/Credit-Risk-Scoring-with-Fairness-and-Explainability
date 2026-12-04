# Credit Risk Scoring with Fairness and Explainability

Which borrowers are likely to be seriously delinquent within two years, and how do the model's errors differ across age groups?

**[Open the live demo](https://credit-risk-scoring-with-fairness-and-explainability-kep4w24vl.streamlit.app/)** (the first load can take a little while)

This project cleans the data, compares five models, calibrates their probabilities, applies a cost-based review cutoff, audits age-group gaps, tries one fairness mitigation, explains individual scores and finishes with a check on held-out applicants. A Streamlit dashboard shows the results.

| Headline (LightGBM) | Validation, 30,000 | Held-out test, 30,000 |
| --- | ---: | ---: |
| ROC-AUC | 0.8631 | **0.8632** |
| Average precision (default rate 0.0668) | 0.3991 | **0.4079** |
| Brier score after calibration | 0.0490 | **0.0486** |
| Equalized-odds difference, before mitigation | 0.147 | **0.190** |
| Equalized-odds difference, after (average of three seeds) | 0.045 | **0.074** |

The validation mitigation numbers come from half of the validation rows (see below). It is a portfolio demonstration, not a lending-decision system.

## Data

The [Give Me Some Credit competition](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) asks for the probability that a borrower experiences serious delinquency within two years. The labeled `cs-training.csv` contains 150,000 rows, ten original predictors, and `SeriousDlqin2yrs`. The separate `cs-test.csv` has no public outcome labels, so it cannot be used to measure performance; it can only be scored for a Kaggle submission.

The initial data audit identified issues that affect both modeling and interpretation:

| Finding in the raw training file | Treatment |
| --- | --- |
| 139,974 non-defaults (93.32%) and 10,026 defaults (6.68%) | Stratified split; report ROC-AUC and average precision rather than accuracy alone |
| `MonthlyIncome` missing in 29,731 rows (19.82%) | Training-set median imputation and a missingness indicator |
| `NumberOfDependents` missing in 3,924 rows (2.62%) | Training-set mode imputation and a missingness indicator |
| One record has age 0 | Remove it before splitting |
| Maximum unsecured revolving utilization 50,708; maximum debt ratio 329,664 | Cap at the training-set 99.5th percentiles and retain above-cap indicators |
| 609 exactly duplicated rows | Retain and document rather than silently delete |

The resulting model input has 13 features. **Age is excluded from model inputs**, but age buckets are retained for the fairness audit. Other features may still carry age-related information.

## Train, validation and test

All three parts are stratified on the outcome and come from `cs-training.csv`, after removing the invalid-age row.

| Part | Applicants | Used for |
| --- | ---: | --- |
| Training | 89,999 | Fitting the models and the preprocessing values |
| Validation | 30,000 | Comparing models, calibration, fairness audit and mitigation |
| Test | 30,000 | One check after the choices were made |

Imputation values and caps are learned from training rows only. LightGBM (highest validation average precision), sigmoid calibration and the 1/11 review cutoff were fixed before `09_final_test.py` was run.

This is a held-out split, **not an external test**. The test rows share the source and period of the training data. They were part of the initial data exploration, and an earlier version of this project trained on them. 172 test rows are identical in every column to a training or validation row.

## Models and probability calibration

Five models share the same split. Logistic regression is an interpretable baseline, random forest a further tree baseline, and XGBoost, LightGBM, and a small ANN expand the comparison. Because the positive class is rare, the boosted models used positive-class weighting. That helped address ranking imbalance but left their raw scores much higher than the observed default frequency.

Validation results:

| Model | ROC-AUC ↑ | Average precision ↑ | Calibrated Brier ↓ | Illustrative cost per 1,000 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8222 | 0.3130 | 0.0540 | 397.5 |
| Random forest | 0.8598 | 0.3872 | 0.0497 | 342.7 |
| XGBoost | **0.8635** | 0.3967 | 0.0491 | 332.6 |
| LightGBM | 0.8631 | **0.3991** | **0.0490** | **332.4** |
| ANN | 0.8584 | 0.3897 | 0.0496 | 347.2 |

The default rate of **0.0668** is also the reference average precision for a constant ranking. The boosted models' mean *raw* scores were around 0.31–0.32. Sigmoid calibration was fitted on validation predictions with **two-fold out-of-fold scoring**: every reported validation probability came from a calibrator fitted without that row. A final calibrator fitted on all validation rows is used for the test rows and the dashboard. Calibrated mean predictions were about 0.067, and LightGBM's Brier score fell from 0.1402 raw to 0.0490.

XGBoost and LightGBM are close enough that the project does not claim a universally best algorithm.

## Held-out test results

| Model | ROC-AUC | Average precision | Calibrated Brier | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8186 | 0.3104 | 0.0539 | 401.1 |
| Random forest | 0.8623 | 0.4073 | 0.0487 | 335.3 |
| XGBoost | 0.8625 | 0.4103 | 0.0486 | 337.1 |
| **LightGBM (chosen on validation)** | 0.8632 | 0.4079 | 0.0486 | 333.0 |
| ANN | 0.8559 | 0.3909 | 0.0492 | 345.1 |

Ranking and probability quality held up. XGBoost has a slightly higher test average precision than LightGBM; the choice was not changed, because picking a model from test results would turn the test set into a second validation set.

## Illustrative decision costs

The study assumes a missed default costs **ten units** and an unnecessary review costs **one unit**. With well-calibrated probabilities and constant error costs, the implied review cutoff is `1 / (10 + 1) = 0.0909`. At that cutoff, LightGBM produced **4,192 false positives**, **578 false negatives**, and **332.4 cost units per 1,000** applicants on validation (4,211, 578 and 333.0 on test).

Costs are **hypothetical units, not currency, expected credit loss, or bank-provided economics**. A false positive here means a non-defaulting person was *flagged for review*, not necessarily denied a loan. Changing the assumed ratio changes the comparison: on validation, LightGBM had the lowest cost at 10:1 and XGBoost at 5:1 and 20:1, all by small margins. The dashboard sidebar recalculates validation decisions for the chosen model and cost ratio.

![Illustrative cost versus cutoff](outputs/evaluation/cost_vs_threshold.png)

## Age-group fairness audit

Validation rows, calibrated LightGBM score and 9.09% review cutoff:

| Age group | Applicants | Observed default rate | Flagged for review | False-positive rate | True-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 25 | 427 | 11.48% | 27.87% | 21.69% | 75.51% |
| 25–59 | 19,922 | 8.41% | 22.91% | 18.32% | 73.01% |
| 60+ | 9,651 | 2.91% | 9.69% | 8.20% | 59.43% |

Fairlearn reports **demographic-parity difference 0.182** and **equalized-odds difference 0.161** on validation, and **0.217** and **0.190** on test. For these metrics, a difference of 0.10 represents a ten-percentage-point gap. Age groups have different observed outcome rates, and the under-25 sample is small (397 applicants and 38 defaults in the test set); the gaps warrant investigation rather than a simple claim that a metric alone proves discrimination.

## Fairness mitigation

Fairlearn `ThresholdOptimizer` decisions are partly random, so every result below uses three seeds.

For development it was fitted on one half of the validation rows and assessed on the other **15,000**:

| LightGBM policy | False positives | False negatives | Cost units / 1,000 | Demographic-parity difference | Equalized-odds difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 10:1 cutoff | 2,077 | 275 | 321.8 | 0.163 | 0.147 |
| Mitigated, seed 42 | 2,580 | 251 | 339.3 | 0.043 | 0.031 |
| Mitigated, seed 43 | 2,590 | 252 | 340.7 | 0.040 | 0.072 |
| Mitigated, seed 44 | 2,570 | 253 | 340.0 | 0.044 | 0.031 |
| **Mitigated, average** | **2,580** | **252** | **340.0** | **0.042** | **0.045** |

For the final check it was fitted on all validation rows and applied to the **30,000 test rows**:

| LightGBM policy | False positives | False negatives | Cost units / 1,000 | Demographic-parity difference | Equalized-odds difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 10:1 cutoff | 4,211 | 578 | 333.0 | 0.217 | 0.190 |
| **Mitigated, average** | **5,279** | **541** | **356.2** | **0.097** | **0.074** |

Both gaps shrank on the test rows, but less than on validation, and false positives and illustrative cost increased. XGBoost's test equalized-odds difference went from 0.170 to 0.048 and the ANN's from 0.287 to 0.055.

The postprocessor uses **randomized age-group-specific decisions** and optimizes a different objective (balanced accuracy) from the cost-based baseline. This is a trade-off demonstration, **not a proposed production policy**.

The chart shows the validation comparison:

![Fairness mitigation comparison](outputs/mitigation/eo_before_after.png)

## Explanations and reliability

SHAP summary and waterfall plots describe the raw LightGBM and XGBoost model outputs for selected validation applicants. Prior late payments and revolving credit utilization are prominent. Common-sample permutation importance checks which inputs change average precision when shuffled. SHAP magnitude and permutation-based AP drop are **different quantities**.

The example cases include a true positive, a false positive with several prior late payments, and a defaulting person just below the cutoff whom LightGBM missed. A local explanation describes why a model assigned a score; it does **not** demonstrate that a feature caused the outcome. Dashboard decisions use the **calibrated** probability, while tree SHAP plots explain the **raw** model output.

![LightGBM SHAP summary](outputs/explainability/lightgbm_shap_beeswarm.png)

Overall calibrated mean predictions were near the observed 6.68% rate, but group reliability differed: among under-25 validation applicants, LightGBM predicted **9.62%** on average against **11.48%** observed; among applicants 60+, it predicted **3.89%** against **2.91%** observed. An overall mean near the target does not guarantee reliable subgroup probabilities.

![Borrower-risk reliability curves](outputs/reliability/reliability_curves.png)

## Run it

Use Python 3.12. From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run dashboard.py
```

That is enough to open the dashboard: `demo/` holds the trained models and summary results it needs, so no data download or training is required.

### Rebuild the results

Download the files from the [competition page](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) into `data/`: `cs-training.csv`, and optionally `cs-test.csv` and `sampleEntry.csv` for a Kaggle submission. The raw data and the full training outputs are not stored in this repository. `demo/` stores the models, preprocessing values and summary tables; validation scores are kept as counts by model, age group, outcome and narrow score band, with no applicant rows or features.

Run the scripts in order:

```powershell
python 01_eda.py
python 02_prepare_data.py
python 03_train_models.py
python 04_evaluate_policies.py
python 05_make_submissions.py   # optional
python 06_mitigation.py
python 07_explainability.py
python 08_reliability_check.py
python 09_final_test.py         # last model check: the held-out test
python 10_export_demo.py        # refresh the files in demo/
streamlit run dashboard.py
```

Training and explanation generation can take several minutes. Package versions can affect the exact numbers.

The dashboard has six tabs: Overview, Data, Models (with calibration), Cutoff & fairness, Explainability, and Score an applicant. Overview shows validation and test side by side; the other tabs explore validation rows.

## Limits

- Give Me Some Credit is an old competition dataset, not current lending data.
- The test set is a held-out split of the same data, not a new source or time period.
- The 10:1 error-cost ratio is an assumption, not bank-supplied economics.
- The dataset has age but no gender or other protected attributes. Removing age as an input does not remove proxies for it.
- The fairness result depends on the random seed and a small under-25 group.
- Nothing here is validated for live lending.

## Interview summary

> “On 150,000 Kaggle applicants, I split the data into training, validation and test, compared five models, calibrated their probabilities and chose a review cutoff from assumed error costs. The chosen model scored about the same on the held-out test, with ROC-AUC 0.86. A fairness mitigation cut the age gap in equalized odds from 0.19 to about 0.07 on test, at the price of more false alarms.”
