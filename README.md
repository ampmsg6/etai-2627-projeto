# Repeat purchase and spend prediction

ETAI 2026/27 group project, NOVA IMS. For each purchase, we predict whether the customer will buy again within 90 days and how much they will spend in that period.

## Setup

Requires Python 3.12. Run all commands from the project root.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS (Terminal)**

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Data

The original CSV files are in `data/` and are never changed. File names and paths are set in `config.yaml`.

## How to run

Run from the project root, in this order.

| Step | Windows | macOS | Output |
|---|---|---|---|
| 1. Explore the data | `.\.venv\Scripts\python.exe eda.py` | `./.venv/bin/python eda.py` | `results/eda/` |
| 2. Clean the data | `.\.venv\Scripts\python.exe prepare_data.py` | `./.venv/bin/python prepare_data.py` | `data/processed/`, `results/clean/` |

All settings (cleaning rules, validation, preprocessing, models) are in `config.yaml`.

Evaluate one model with the shared pipeline:

```bash
python main.py --task classification --model decision_tree
python main.py --task classification --model logistic_regression
python main.py --task regression --model decision_tree
```

Each run records its scores in `results/runs.csv` and writes the full report to `results/run_<run>.txt`. Add `--holdout` for the final holdout check.

`--model` selects settings from `models.options` for that run. `train.py` uses the active `models.classification` and `models.regression` settings. Use `--classifier` and `--regressor` to override those choices for final training.

Choose the models on the development folds, then evaluate the selected classifier once on the holdout before fitting the final models:

```bash
python main.py --task classification --model logistic_regression --holdout
python train.py --classifier logistic_regression --regressor decision_tree
python predict.py
```

`predict.py` writes `results/submission.csv` with `ID` and `repeat_purchase_90d` predictions. The run report contains the holdout metrics.

To keep a submission for each classifier, run the Logistic Regression steps above, then:

```bash
python predict.py --submission-file results/submission_logistic_regression.csv --regression-file results/regression_predictions_logistic_regression.csv
python train.py --classifier decision_tree --regressor decision_tree --model-file models/decision_tree_models.joblib
python predict.py --model-file models/decision_tree_models.joblib --submission-file results/submission_decision_tree.csv --regression-file results/regression_predictions_decision_tree.csv
```

Upload each classification CSV as a separate Kaggle submission.

## Project structure

```text
etai-2627-projeto/
├── data/                     original CSV files (processed/ is created by prepare_data.py)
├── src/
│   ├── data.py               loads the original and cleaned files
│   ├── data_diagnostics.py   EDA checks
│   ├── preprocessing.py      cleaning, features and preprocessing
│   ├── validation.py         time-based splits
│   ├── models.py             models and full pipelines
│   └── evaluate.py           metrics, cross-validation and holdout
├── models/                   saved models (not tracked)
├── results/                  reports and predictions (not tracked)
├── eda.py                    exploratory data analysis
├── prepare_data.py           cleans train and test and saves them
├── config.yaml               all settings
└── requirements.txt
```

## Authors

Group 22

- António Gonçalves (20260536)
- Inês Calado (20260537)
- Inês Cruz (20260676)
- Mariana Sobral (20260489)