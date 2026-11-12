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

To check that the data is complete:

```powershell
.\.venv\Scripts\python.exe -m src.check_data    # Windows
./.venv/bin/python -m src.check_data            # macOS
```

## Project structure

```text
etai-2627-projeto/
├── data/             original CSV files
├── notebooks/        exploration
├── src/              pipeline code
├── models/           saved models (not tracked)
├── results/          predictions and reports (not tracked)
├── config.yaml       paths, targets and seed
└── requirements.txt
```

## Authors

Group 22

- António Gonçalves (20260536)
- Inês Calado (20260537)
- Inês Cruz (student number)
- Mariana Sobral (20260489)