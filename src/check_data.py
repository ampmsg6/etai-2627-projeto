"""Executar com: python -m src.check_data."""

import argparse

from src.data import load_config, load_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Verificar os CSV originais do projeto.")
    parser.parse_args()

    try:
        tables = load_data()
    except FileNotFoundError as error:
        print(error)
        return 1

    print("Ficheiros carregados:")
    for name, table in tables.items():
        rows, columns = table.shape
        print(f"  {name}: {rows} linhas, {columns} colunas")

    train = tables["train"]
    test = tables["test"]
    clients = tables["clientes"]
    sample = tables["sample_submission"]
    targets = load_config()["targets"]
    classification = targets["classification"]
    regression = targets["regression"]

    required = {
        "train": {"ID", "customer_id", classification, regression},
        "test": {"ID", "customer_id"},
        "clientes": {"customer_id"},
        "sample_submission": {"ID", classification},
    }
    for name, columns in required.items():
        missing = columns - set(tables[name].columns)
        if missing:
            print(f"Erro: faltam colunas em {name}: {', '.join(sorted(missing))}")
            return 1

    checks = {
        "IDs de treino preenchidos e unicos": train["ID"].notna().all()
        and train["ID"].is_unique,
        "IDs de teste preenchidos e unicos": test["ID"].notna().all()
        and test["ID"].is_unique,
        "IDs de clientes preenchidos e unicos": clients["customer_id"].notna().all()
        and clients["customer_id"].is_unique,
        "Treino e teste sem IDs de linha em comum": not bool(
            set(train["ID"]) & set(test["ID"])
        ),
        "Submissao com os IDs do teste na mesma ordem": sample["ID"].equals(test["ID"]),
        "Todos os clientes existem em clientes.csv": train["customer_id"].isin(
            clients["customer_id"]
        ).all()
        and test["customer_id"].isin(clients["customer_id"]).all(),
    }
    print("\nEstrutura dos dados:")
    for description, passed in checks.items():
        print(f"  {'OK' if passed else 'ERRO'}: {description}")

    features = train.drop(columns=["ID", "customer_id", classification, regression])
    positive_missing = train[classification].eq(1) & train[regression].isna()
    print("\nPontos para explorar e limpar:")
    print(f"  Linhas de treino sem atributos: {int(features.isna().all(axis=1).sum())}")
    print(f"  Compras com retorno e gasto futuro ausente: {int(positive_missing.sum())}")
    print(f"  Gastos futuros observados: {int(train[regression].notna().sum())}")
    print("\nEsta verificacao nao limpa os dados nem avalia modelos.")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
