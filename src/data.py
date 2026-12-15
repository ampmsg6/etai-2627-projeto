"""Load the original CSV files."""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data() -> dict[str, pd.DataFrame]:
    config = load_config()
    data_dir = PROJECT_ROOT / config["data_dir"]
    paths = {name: data_dir / filename for name, filename in config["files"].items()}

    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {data_dir}: {', '.join(missing)}")

    return {name: pd.read_csv(path) for name, path in paths.items()}


def load_processed(names=("train", "test"), config: dict | None = None) -> dict[str, pd.DataFrame]:
    """Cleaned train and test, saved by prepare_data.py."""
    config = load_config() if config is None else config
    folder = PROJECT_ROOT / config["processed"]["dir"]
    paths = {name: folder / config["processed"][name] for name in names}

    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)} in {folder}. Run: python prepare_data.py")

    date = config["eda"]["date_column"]
    return {name: pd.read_csv(path, parse_dates=[date]) for name, path in paths.items()}