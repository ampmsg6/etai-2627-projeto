"""Loading: the configuration, the original CSV files (never modified) and clientes.csv."""
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str = None) -> dict:
    """Reads config.yaml from the project root (or another file, if given)."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def output_dir(config: dict, key: str) -> Path:
    """A folder from the `output` section of config.yaml, created if needed."""
    folder = PROJECT_ROOT / config["output"][key]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_data(data_config: dict) -> dict:
    """Loads the four CSV files listed in config.yaml, with the purchase date parsed."""
    data_dir = PROJECT_ROOT / data_config["dir"]
    paths = {name: data_dir / filename for name, filename in data_config["files"].items()}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {data_dir}: {', '.join(missing)}")

    tables = {name: pd.read_csv(path) for name, path in paths.items()}
    date = data_config["date_column"]
    for name in ("train", "test"):
        tables[name][date] = pd.to_datetime(tables[name][date], errors="coerce")
    return tables


def attach_clients(df: pd.DataFrame, clientes: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """Joins the chosen clientes.csv columns on customer_id. Keeps every row, in the same order."""
    columns = data_config.get("clientes_columns") or []
    if not columns:
        return df
    key = data_config["customer_column"]
    extra = clientes[[key, *columns]].drop_duplicates(subset=key)
    return df.merge(extra, on=key, how="left", validate="many_to_one")
