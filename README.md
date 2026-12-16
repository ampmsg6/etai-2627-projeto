# Repeat purchase and spend prediction

ETAI 2026/27 group project, NOVA IMS. For each purchase, we predict whether the customer will buy again within 90 days (classification) and how much they will spend in that period (regression).

- Repository: https://github.com/ampmsg6/etai-2627-projeto
- Kaggle team: ATI_Group_22

## Setup

Tested with Python 3.13. Run all commands from the project root.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**macOS (Terminal)**

XGBoost needs the OpenMP runtime on macOS. Install it once with [Homebrew](https://brew.sh): `brew install libomp`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The original CSV files (`train.csv`, `test.csv`, `clientes.csv`, `sample_submission.csv`) are in `data/` and are never changed. `prepare_data.py` writes the cleaned versions to `data/processed/`.

## Data exploration and cleaning

`python eda.py` writes the full report to `results/eda/`. The decisions it led to, applied by `prepare_data.py` (rules in `config.yaml`, code in `src/preprocessing.py`):

| Column(s) | Problem found | What we did |
|---|---|---|
| 65 train rows | Only the ID and the targets; the 10 duplicate rows found were all among them | Dropped (train only) |
| `prior_mean_purchase_value` | 78 rows differ from `prior_total_spend / prior_purchase_count` (sign flipped, 1e9 or inflated 8-25x) | Rebuilt as total / count |
| `spend_365d` | 15 negatives (right value, sign flipped); 54 rows above the all-time spend, which is impossible | Sign fixed; impossible values set to missing and rebuilt when the history allows it |
| `days_since_previous_purchase`, `prior_mean_gap_days` | 16 negative values each | Set to missing (validity rules), imputed in the pipeline |
| History columns (gaps, mean, std, min, max) | Always missing on first purchases (Cramér's V up to 0.999) | `is_first_purchase` feature, median imputation |
| `prior_std_gap_days`, `prior_mean_gap_days`, `prior_std_purchase_value` | Still missing for customers with a history, linked to the purchase year (Cramér's V 0.25-0.36) | Median + `_was_missing` flag |
| `payment_type`, `salesperson`, `warehouse`, `transport_method`, `spend_365d` | About 4% missing, no link to any column (Cramér's V < 0.1) | Simple imputation, no flag |
| `Custo > Total Liquido` | 39 sales at a loss, but they behave like real sales (repeat rate 0.74 vs 0.55) | Kept |
| `random_noise` | Spearman about 0 with both targets | Dropped |
| `spend_next_90d` | 196 customers returned but their spend is missing | Kept for the classification, left out of the regression |
| `commercial_zone` | 21% of test rows have a zone never seen in train | One-hot ignores unseen categories; categories with fewer than 10 rows are grouped |
| Monetary columns | Long right tails, but the rows break no rule | Kept; clipping at the 1st/99th percentile was tested and did not help |

Main findings:
- 94.5% of the test rows are from customers that also appear in train. 80% of the train rows are from customers with 10+ purchases, so the history columns are very important.
- The variables most related to returning are the purchase frequency and the gaps between purchases (Spearman 0.43 for `purchase_count_365d`, -0.41 for `prior_mean_gap_days`). The amounts of the current purchase have almost no relation (below 0.07).
- The spend is very skewed (skewness 2.74, mean 1877, median 967, max around 25 000). With log1p the skewness goes to -0.57, so we also tested the regression models on log(1 + spend).
- The repeat rate is different every year (between 0.48 and 0.63) and the test set comes after the train set. This is why we use time-based validation.

## How to run

With the environment active, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Explore the data | `python eda.py` | `results/eda/` |
| 2. Clean the data | `python prepare_data.py` | `data/processed/`, `results/clean/` |
| 3. Evaluate a model | `python main.py --task classification` | `results/runs.csv`, `results/run_<run>.txt` |
| 4. Compare the models | `python compare.py` | `results/model_comparison.csv` |
| 5. Train the final models | `python train.py` | `models/final_models.joblib` |
| 6. Predict the test set | `python predict.py` | `results/submission.csv`, `results/regression_predictions.csv` |
| 7. Explain the models | `python explain.py` | `results/explain/` |
| 8. Open-ended section | `python analysis.py` | `results/analysis/` |

All settings are in `config.yaml`.

### Evaluating models

`main.py` runs nested time-based cross-validation (Optuna tuning inside each fold), so the score is not biased by the tuning. Without options it evaluates the models in `models.classification` and `models.regression`. To try another model from `models.options`:

```bash
python main.py --task classification --model xgboost
python main.py --task regression --model adaboost
```

Add `--holdout` to check the chosen model once on the last 12 months, which are never used for choosing. With 20 trials a run takes several minutes; lower `tuning.n_trials` while testing.

Preprocessing variants (imputer, encoder, outlier clipping, anomaly score) are changed in the `preprocessing` section of `config.yaml` and evaluated with the same command. `compare.py` then tests the best run against each of the others with the corrected paired t-test.

**Experiments in `results/runs.csv`** (20 trials each, then `python compare.py`):
- Models: `python main.py --task classification --model <name>` for `decision_tree`, `logistic_regression`, `adaboost`, `random_forest` and `xgboost`; `python main.py --task regression --model <name>` for `decision_tree`, `adaboost`, `random_forest` and `xgboost`. The regression options train on log(1 + spend) except the forest.
- Log vs raw spend: for the forest, add `target_transform: log1p` to `options.regression.random_forest` and prefix its search space with `model__regressor__`. For XGBoost, do the opposite (remove `target_transform` and the `regressor__` prefix). Then run `python main.py --task regression --model <name>`.
- Preprocessing variants of the final forests: change one setting in `preprocessing` and run `python main.py`: `numeric_strategy` `knn` or `iterative`, `outliers.method: clip`, `anomaly.method` `isolation_forest` or `lof`, `encoder: target`.

### Final models and Kaggle

The final models are Random Forests for both tasks (median imputation, one-hot encoding, no outlier clipping, no anomaly score). We chose them because no other model or variant was significantly better. `train.py` tunes them on the folds, picks the F1 threshold and fits them on all of `train.csv`. `predict.py` writes `results/submission.csv` (`ID`, `repeat_purchase_90d`), the file submitted to Kaggle.

### Predicting one purchase

```bash
python client.py examples/returning_customer.json
python client.py examples/new_customer.json
```

The JSON holds one purchase with the columns of `test.csv`. For a new customer the history columns can be left out.

### Open-ended section

`analysis.py` checks if the predictions can be trusted: stability of the scores over time, calibration of the probabilities (Brier score and reliability diagram) and an interval for the spend using the trees of the forest.

## Modelling choices

### Validation

The test set comes after the train set, so we validate by time. The last 12 months are the holdout. The rows before that are split into 4 expanding folds of 6 months. The target looks 90 days ahead, so we leave out the 90 days before each validation fold. The tuning (Optuna, 20 trials) uses 3 inner time folds inside each outer fold (nested CV).

### Metrics

For classification we compare models with ROC-AUC because it does not depend on a threshold. After that, the threshold is tuned on the folds for F1, which is the Kaggle metric. For regression we use RMSE because big errors on customers who spend a lot matter more. We also report MAE and R². All models are compared with a dummy model.

### Feature engineering

The new features are in `add_features` (`src/preprocessing.py`). They only use the row itself, so they are known at the time of the purchase:
- `is_first_purchase`, `customer_years`: new customers don't have history.
- `purchases_per_year`, `overdue_ratio`: how often the customer buys and how late this purchase is compared to their usual gap.
- `count_share_90d`, `spend_share_90d`: how much of the last year's purchases happened in the last 90 days.
- `discount_rate`, `margin_rate`, `current_vs_mean`, `mean_value_365d`: this purchase compared to the customer's usual purchases.

In the SHAP results, `purchases_per_year` is the 2nd most important feature for classification and `margin_rate` and `discount_rate` are in the top 8.

### Feature selection

`VoteSelector` (`src/models.py`) is a step of the pipeline, so it is fitted again on each training fold. Three models vote: a random forest and a gradient boosting model vote for features with importance above the mean, and an L1 model (logistic regression or Lasso) votes for features with non-zero weight. A feature is kept if it has at least `min_votes` votes. `min_votes` (1 to 3) is tuned together with the model.

### Classification and regression together

The spend is only predicted for purchases that the classifier predicts will return. The regression is trained only on customers who returned.

## Results

Scores from the time-based validation. The holdout (last 12 months) was only used at the end.

| | Classification | Regression |
|---|---|---|
| Final model | Random Forest | Random Forest (raw spend) |
| Nested CV | ROC-AUC 0.793 ± 0.010 | RMSE 1916 |
| Holdout | ROC-AUC 0.810, F1 0.788 | RMSE 1803, MAE 1092, R² 0.53 |
| Kaggle (public F1) | 0.813 | |

The full comparison is in `results/model_comparison.csv` (corrected paired t-test).

Classification: Random Forest and XGBoost have no significant difference (p = 0.49). Only the decision tree is significantly worse.

Regression: we tested the two best models with and without log(1 + spend). The log made both worse: Random Forest 1916 vs 2091 (better without log in all 4 folds, p = 0.052) and XGBoost 1950 vs 2143. With log the model predicts lower values for customers who spend a lot, and those errors increase the RMSE. Without log, Random Forest and XGBoost have no significant difference (p = 0.55), like in the classification. We kept the Random Forest because it had the lower RMSE and it is the same model as in the classification. The decision tree is the only model significantly worse than the final forest, and the iterative imputer is the only preprocessing variant that is significantly worse.

### Explainability

Customers who bought many times in the last year are more likely to return. Customers with one purchase and long gaps are less likely. For the spend, the most important feature is the spend in the last year. Kernel SHAP and LIME agree on 3 to 5 of the top 5 features for each explained customer. The LIME local fit is good for the customers most likely to return (R² 0.61 and 0.66) but weak for the others (R² 0.12 to 0.25), so for those customers we trust Kernel SHAP more.

### Open-ended section results

From `python analysis.py`:
- The scores are stable over time (ROC-AUC between 0.78 and 0.81 in all periods).
- The Brier score is 0.18 to 0.19. In the most recent periods the predicted probabilities are a bit lower than the real repeat rate, which has been going up.
- The interval between the 10th and 90th percentile of the trees only covers about 40% of the real spends, so it does not work as a prediction interval. But wider intervals do have bigger errors (Spearman 0.41 to 0.65), so the width can be used to see which predictions are less reliable.

### Business use

Customers with a low probability of returning can be targeted with incentives. Customers predicted to return and spend a lot can be prioritised for retention. The threshold (0.381) was tuned for F1, so the model predicts more returns than there really are. If the budget is limited, the team can sort customers by probability instead.

## Project structure

```text
etai-2627-projeto/
├── data/                     original CSV files (processed/ is created by prepare_data.py)
├── examples/                 purchases for client.py
├── src/
│   ├── data.py               loads the original and cleaned files
│   ├── data_diagnostics.py   EDA checks
│   ├── preprocessing.py      cleaning, features, preprocessing and anomaly score
│   ├── validation.py         time-based splits (holdout and expanding folds)
│   ├── models.py             models and full pipelines (with feature selection)
│   ├── tuning.py             Optuna tuning and nested cross-validation
│   ├── evaluate.py           metrics, F1 threshold, holdout and paired t-test
│   ├── results.py            scoreboard and run reports
│   ├── explainability.py     Kernel SHAP and LIME
│   └── reliability.py        stability, calibration and spend intervals
├── models/                   saved models (not tracked)
├── results/                  runs.csv, model_comparison.csv and the four text reports are tracked, the figures are not
├── eda.py
├── prepare_data.py
├── main.py
├── compare.py
├── train.py
├── predict.py
├── client.py
├── explain.py
├── analysis.py
├── config.yaml               all settings
└── requirements.txt
```

## Authors

Group 22

- António Gonçalves (20260536)
- Inês Calado (20260537)
- Inês Cruz (20260676)
- Mariana Sobral (20260489)