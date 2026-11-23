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

The original files are in `data/` and are never modified. File names and paths are set in `config.yaml`.

## Exploratory data analysis

```powershell
.\.venv\Scripts\python.exe eda.py    # Windows
./.venv/bin/python eda.py            # macOS
```

It writes a report (`eda_report.txt`) and figures to `results/eda/`. The checks are in `src/data_diagnostics.py` and the EDA settings are in the `eda` section of `config.yaml`. The EDA only diagnoses the data; it does not clean it.

## Cleaning

```powershell
.\.venv\Scripts\python.exe prepare_data.py    # Windows
./.venv/bin/python prepare_data.py            # macOS
```

It saves `train_clean.csv` and `test_clean.csv` to `data/processed/` and a summary to `results/clean/`. Decisions:

| Issue | Decision |
|---|---|
| 65 train rows with only ID and targets | Dropped (train only) |
| Wrong `prior_mean_purchase_value`, `spend_365d` | Rebuilt from other columns, or set to missing |
| 196 customers who returned, with no `spend_next_90d` | Rebuilt as the sum paid in their later purchases within 90 days (97% match on known rows): 141 rebuilt; 55 stay missing and are left out of the regression only |
| `Custo > Total Liquido` (39 rows) | Kept: real sales, not an error |
| Outliers | Not treated by default; `outliers.method` in `config.yaml` is compared in validation |
| `commercial_zone` | Not used: 21% of test rows are in zones never seen in train |
| `random_noise` | Dropped (no relation to either target) |


## Project structure

```text
etai-2627-projeto/
├── data/             original CSV files
├── src/              pipeline code
│   ├── data.py               loads the CSV files
│   └── data_diagnostics.py   EDA checks (missing values, duplicates, invalid values, ...)
├── models/           saved models (not tracked)
├── results/          predictions and reports (not tracked)
├── eda.py            exploratory data analysis
├── prepare_data.py            
├── config.yaml       paths, targets, seed and EDA settings
└── requirements.txt
```

## Authors

Group 22

- António Gonçalves (20260536)
- Inês Calado (20260537)
- Inês Cruz (20260676)
- Mariana Sobral (20260489)
