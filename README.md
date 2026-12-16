# Repeat purchase and spend prediction

ETAI 2026/27 group project, NOVA IMS. For each purchase, we predict whether the customer will buy again within 90 days (classification) and how much they will spend in that period (regression).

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

What the exploration showed:
- 94.5% of the test rows come from customers already in train, and 80% of the train rows come from customers with 10 or more purchases, so the purchase history carries most of the signal.
- Returning depends on frequency and rhythm, not on the current purchase: `purchase_count_365d` has a Spearman of 0.43 with the target and `prior_mean_gap_days` -0.41, while the amounts paid in the current purchase stay below 0.07.
- The spend is right-skewed (skewness 2.74, mean 1877 vs median 967, maximum about 25 000); log1p brings it to -0.57, so the regressors were also tried on log(1 + spend).
- The repeat rate changes from year to year (0.48 to 0.63) and the test set is later than train, so we validate on time-ordered folds.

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

`main.py` runs nested time-based cross-validation (Optuna tuning inside every fold), so the score is not biased by the tuning. Without options it evaluates the models in `models.classification` and `models.regression`. To try another model from `models.options`:

```bash
python main.py --task classification --model xgboost
python main.py --task regression --model adaboost
```

Add `--holdout` to check the chosen model once on the last 12 months, which are never used for choosing. With 20 trials a run takes several minutes; lower `tuning.n_trials` while testing.

Preprocessing variants (imputer, encoder, outlier clipping, anomaly score) are changed in the `preprocessing` section of `config.yaml` and evaluated with the same command. `compare.py` then tests the best run against each of the others with the corrected paired t-test.

**Experiments in `results/runs.csv`** (20 trials each, then `python compare.py`):
- Models: `python main.py --task classification --model <name>` for `decision_tree`, `logistic_regression`, `adaboost`, `random_forest` and `xgboost`; `python main.py --task regression --model <name>` for `decision_tree`, `adaboost`, `random_forest` and `xgboost`. The regression options train on log(1 + spend) except the forest.
- Forest on log(1 + spend): add `target_transform: log1p` to `options.regression.random_forest`, prefix its search space with `model__regressor__` and run `python main.py --task regression --model random_forest`.
- Preprocessing variants of the final forests: change one setting in `preprocessing` and run `python main.py`: `numeric_strategy` `knn` or `iterative`, `outliers.method: clip`, `anomaly.method` `isolation_forest` or `lof`, `encoder: target`.

### Final models and Kaggle

The final models are Random Forests for both tasks (median imputation, one-hot encoding, no outlier clipping, no anomaly score), chosen because no other model or variant was significantly better. `train.py` tunes them on the folds, picks the F1 threshold and fits them on all of `train.csv`. `predict.py` writes `results/submission.csv` (`ID`, `repeat_purchase_90d`), the file submitted to Kaggle.

### Predicting one purchase

```bash
python client.py examples/returning_customer.json
python client.py examples/new_customer.json
```

The JSON holds one purchase with the columns of `test.csv`. For a new customer the history columns can be left out.

### Open-ended section

`analysis.py` asks whether the commercial team can trust the predictions: stability of the scores over time, calibration of the probabilities (Brier score and reliability diagram) and an interval for the spend from the trees of the forest.

## Results

All scores below come from the time-based validation; the holdout (last 12 months) was only used once, at the end.

| | Classification | Regression |
|---|---|---|
| Final model | Random Forest | Random Forest (raw spend) |
| Nested CV | ROC-AUC 0.793 ± 0.010 | RMSE 1916 |
| Holdout | ROC-AUC 0.810, F1 0.788 | RMSE 1803, MAE 1092, R² 0.53 |
| Kaggle (public F1) | 0.813 | |

Random Forest and XGBoost are tied on the classification (corrected paired t-test, p = 0.49); only the decision tree is significantly worse. In the regression, the forest on the raw spend beat the same forest on log(1 + spend) in all 4 folds (RMSE 1916 vs 2091, p = 0.052, just above 0.05), so we kept the raw spend: log1p lowers the skewness, but it pulls the predictions towards the median and costs RMSE on the customers who spend the most. Among the models, only the decision tree is significantly worse than the final forest; among the preprocessing variants, only the iterative imputer is. The full comparison is in `results/model_comparison.csv`.

**What drives the predictions.** Customers who bought often in the last year return; customers with a single purchase and long gaps between purchases do not. The spend follows the spend of the last year. Kernel SHAP and LIME agree on 4 to 5 of the top 5 features of every explained customer.

**Can the commercial team trust it?** (`python analysis.py`)
- The scores are stable over time: ROC-AUC between 0.78 and 0.81 in every period.
- The probabilities can be read as percentages (Brier 0.18 to 0.19), but in recent periods they are a few points below the real repeat rate, which has been rising.
- The interval between the 10th and 90th percentile of the trees covers only about 40% of the real spends, so it is not a prediction interval. Its width still ranks the predictions by reliability (Spearman 0.41 to 0.65 with the error).

**How to use it.** Customers with a low probability of returning are the ones to target with incentives. Those predicted to return with a high spend are the ones to prioritise for retention. The threshold (0.381) was chosen for F1, so the tool flags more customers as returning than actually do; a team with a limited budget can rank by probability instead.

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
├── results/                  runs.csv and model_comparison.csv are tracked, the rest is not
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