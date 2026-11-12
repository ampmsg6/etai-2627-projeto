# Purchase prediction (ETAI 2026/27)

This NOVA IMS group project uses purchase data to predict whether a customer will buy again within 90 days and how much they will spend on subsequent purchases in that period.

The starter code loads and checks the data. The group will write the cleaning rules, train the models and build the interface.

## Getting started

1. Set up the Python environment with the commands below.
2. Run the data check.
3. Open `notebooks/01_exploracao_inicial.ipynb` to explore the data.
4. Agree on who will take each task. [Group plan](PLANO.md)

We will submit to Kaggle once we have a classifier and a way to evaluate it. Check the competition deadline. The submission counts towards the grade.

## Project files

```text
projecto/
├── Project_data/                 # Original CSV files, kept locally
├── notebooks/
│   └── 01_exploracao_inicial.ipynb
├── src/
│   ├── data.py                   # Reads the configuration and CSV files
│   └── check_data.py             # Checks the data from the terminal
├── models/                       # For saved models
├── results/                      # Generated results and predictions
├── docs/
│   └── GITHUB.md                 # GitHub collaboration guide
├── config.yaml                   # File paths, target names and seed
├── requirements.txt             # Python dependencies
├── PLANO.md                      # Group tasks
└── README.md
```

Git ignores the CSV files, local PDFs, saved models and generated results. The assignment PDFs can stay in the project root. After cloning the repository, get the four CSV files from the course and put them in `Project_data/`.

## Python setup

We recommend Python 3.12. Run the commands from the project root.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.check_data
.\.venv\Scripts\python.exe -m jupyterlab
```

### Mac (Terminal)

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m src.check_data
./.venv/bin/python -m jupyterlab
```

If the command to create the environment is unavailable, install Python 3.12. [Python downloads](https://www.python.org/downloads/)

The commands call the Python interpreter in `.venv` directly, so activating the environment is optional.

Open the exploration notebook in JupyterLab. If you use VS Code, select the interpreter in `.venv` as the notebook kernel.

## Data check

Run `python -m src.check_data` with the environment's Python interpreter. It confirms that the four CSV files are present and reports how many rows and columns they contain. It checks the identifiers, including whether the sample submission lists the test IDs in the same order. It also flags rows with no purchase attributes and positive cases with a missing future spending amount.

The check opens the CSV files for reading only.

## Working together

- Keep the original CSV files and write the cleaning rules in code.
- Set relative paths in the configuration. A path such as `C:\Users\...` depends on the computer.
- Agree on who will edit each notebook to avoid conflicts.
- Put reusable code in `src/` and keep exploratory work in `notebooks/`.
- Before sharing a notebook, restart the kernel and run all cells in order. Clear the saved outputs to reduce conflicts and keep the data local.
- Record the reasons for your decisions, especially when you exclude data or choose a model.

## Next steps

Clean the data and set up temporal validation before working on classification and regression. Once the models are ready, explain their predictions and build the interface. Each task will have its own commands for training and prediction. [Group plan](PLANO.md)

The GitHub guide explains how to clone the group repository and contribute changes. [GitHub guide](docs/GITHUB.md) · [Group repository](https://github.com/ampmsg6/etai-2627-projeto)
