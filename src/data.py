"""Carregar os CSV originais sem os modificar."""

from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    """Ler a configuração a partir da pasta do projeto, não do terminal."""
    with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data() -> dict[str, pd.DataFrame]:
    """Ler os quatro ficheiros indicados na configuração."""
    config = load_config()
    data_dir = PROJECT_ROOT / config["data_dir"]
    paths = {name: data_dir / filename for name, filename in config["files"].items()}

    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Faltam ficheiros em {data_dir}: {', '.join(missing)}. "
            "Copiar os CSV originais da unidade curricular para essa pasta."
        )

    return {name: pd.read_csv(path) for name, path in paths.items()}
