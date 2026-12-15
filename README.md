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

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The original CSV files (`train.csv`, `test.csv`, `clientes.csv`, `sample_submission.csv`) are in `data/` and are never changed. `prepare_data.py` writes the cleaned versions to `data/processed/`.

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