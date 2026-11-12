# Repeat Purchase and Spend Prediction -- ETAI 2026/27

Group project for NOVA IMS. For every purchase made at *Everything & Then Some*, a wholesale company, the pipeline answers two questions:

1. **Will this customer buy again within the next 90 days?** This is a classification task, and its predictions are submitted to Kaggle.
2. **How much will they spend in that period?** This is a regression task, for the customers predicted to return.

See `data/README.md` for the data files.

## Project structure

```
.
├── main.py                  # entry point: train, predict (batch) and client (one purchase)
├── config.yaml              # every setting that can change without editing code
├── requirements.txt
├── src/
│   ├── data.py              # loading: config, CSV files, clientes.csv join
│   ├── preprocessing.py     # row-preserving cleaning, training-only row removal, engineered features,
│   │                        # the temporal holdout split and the deployable ColumnTransformer
│   ├── model.py             # classifiers and regressors + build_pipeline(): preprocessing + model as one estimator
│   ├── evaluate.py          # temporal cross-validation (TemporalKFold) and the metrics of both tasks
│   ├── results.py           # saves each run's report and scores, and the trained models
│   └── inference.py         # predictions with the saved models, coherent across both tasks
├── experiments/             # decision code (no notebooks)
│   ├── check_data.py        # structure and integrity checks of the CSV files
│   ├── eda.py               # exploratory analysis -> results/eda/
│   └── compare_models.py    # all algorithms on the same temporal folds
├── examples/                # sample purchases for the client
├── models/                  # saved models (not tracked in git)
├── results/                 # run reports, runs tables, predictions (not tracked in git)
├── docs/                    # group guides
└── data/
    ├── train.csv, test.csv, clientes.csv, sample_submission.csv
    └── README.md
```

## Environment setup

You only need to do this once per machine. Use Python 3.12 or 3.13 and run every command from the project root (the folder with `config.yaml`).

### macOS / Linux
```bash
python3 -m venv .venv                # creates an isolated Python environment in .venv
source .venv/bin/activate            # activates it
pip install -r requirements.txt      # installs the packages this project needs
```

### Windows -- PowerShell
```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## How to run

With the environment activated, the commands are the same on macOS and Windows:

| Step | Command | Output |
|---|---|---|
| Train both models | `python main.py train --task all` | `models/*.joblib`, `results/run_<task>_<run>.txt`, `results/runs_<task>.csv` |
| Train one task | `python main.py train --task classification` (or `regression`) | the same, for one task |
| Predict `test.csv` | `python main.py predict` | `results/submission.csv` (Kaggle: `ID, repeat_purchase_90d`), `results/regression_predictions.csv` (`ID, repeat_purchase_90d, spend_next_90d`, for the rows predicted to return) |
| One new purchase | `python main.py client --input examples/new_customer.json` | probability, decision and spend in the next 90 days |

Prediction never retrains: it loads the saved models. To use another configuration file, add `--config other.yaml` before the command.

Decision code:

| Command | What it does |
|---|---|
| `python -m experiments.check_data` | checks the CSV files (IDs, order of the sample submission, missing targets) |
| `python -m experiments.eda` | writes the exploratory summary and figures to `results/eda/` |
| `python -m experiments.compare_models --task classification` | compares every algorithm on the same temporal folds |

## Pipeline progress

This table is updated after every change to the pipeline, to show what changed and why.

| Version | Added to the pipeline |
|---|---|
| 1 | Baseline from raw data to predictions, for both tasks. It has row-preserving cleaning, training-only row removal and fixed-formula features. Validation is temporal: 5 expanding-window folds with a 90-day gap, plus a holdout with the latest 20% of dates. Preprocessing and the model are one `Pipeline`. Classification uses logistic regression and regression uses a random forest on `log1p(spend)`. The no-model floor (a dummy) is scored on the same folds, and every run is logged to the runs table. It includes batch prediction and a client for one purchase. |

## Preprocessing decisions

*(From `experiments/eda.py`. To be completed by the group.)*

| Column(s) | Issue found | What was done |
|---|---|---|
| `prior_mean_purchase_value`, `spend_365d` | `1e9` placeholder values | set to `NaN` (`diagnostics.sentinel_values`) |
| monetary totals, day gaps, historical spend | negative values, which are impossible | set to `NaN` (`diagnostics.non_negative_columns`) |
| whole rows | 65 training rows with no attributes; exact duplicates | dropped from training only |
| `spend_next_90d` | 229 returning customers with no recorded spend | unknown target, not 0: left out of regression training |
| `random_noise` | no expected relation to the targets | excluded (`data.drop_columns`); to be confirmed by feature selection |

## Model evaluation

**Validation.** `test.csv` holds later purchases than `train.csv`, so validation follows time. Each fold trains on the past and validates on the next block of dates. Training rows less than 90 days before the validation block are left out, because their target already looks into it. The latest 20% of dates form a holdout that is only scored once, to evaluate the final recipe.

**Metrics.**
- **Classification:** ranked by ROC-AUC, with accuracy, precision, recall, F1 and others also reported. These other metrics depend on `classification.threshold`.
- **Regression:** ranked by RMSE, with MAE and R² also reported, on customers who actually returned.

**Coherence between the two tasks.** A customer predicted not to return gets a predicted spend of 0. The client also shows the expected spend (probability × spend if they return), which can be used to rank customers by value.

**Runs table.** Every training run adds one row to `results/runs_<task>.csv`, with the model, its params, the selection metric (mean, std and every fold), the no-model floor and the holdout scores. The full report is in `results/run_<task>_<run>.txt`. Runs can only be compared when they used the same data, cleaning and folds.

## Authors

Group 22

- António Gonçalves (20260536)
- Inês Calado (20260537)
- Inês Cruz (student number)
- Mariana Sobral (20260489)
