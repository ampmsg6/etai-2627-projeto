"""
Checks that the original CSV files are complete and consistent. Read-only.

    python -m experiments.check_data
"""
from src.data import load_config, load_data


def main() -> int:
    data_config = load_config()["data"]
    try:
        tables = load_data(data_config)
    except FileNotFoundError as error:
        print(error)
        return 1

    print("Files loaded:")
    for name, table in tables.items():
        print(f"  {name}: {table.shape[0]} rows, {table.shape[1]} columns")

    train, test = tables["train"], tables["test"]
    clients, sample = tables["clientes"], tables["sample_submission"]
    id_col, customer = data_config["id_column"], data_config["customer_column"]
    clf, reg = data_config["targets"]["classification"], data_config["targets"]["regression"]

    required = {
        "train": {id_col, customer, clf, reg},
        "test": {id_col, customer},
        "clientes": {customer},
        "sample_submission": {id_col, clf},
    }
    for name, columns in required.items():
        missing = columns - set(tables[name].columns)
        if missing:
            print(f"Error: {name} is missing columns {', '.join(sorted(missing))}")
            return 1

    checks = {
        "Train IDs filled and unique": train[id_col].notna().all() and train[id_col].is_unique,
        "Test IDs filled and unique": test[id_col].notna().all() and test[id_col].is_unique,
        "Customer IDs filled and unique in clientes.csv": clients[customer].notna().all()
        and clients[customer].is_unique,
        "No row ID in both train and test": not bool(set(train[id_col]) & set(test[id_col])),
        "Sample submission lists the test IDs in the same order": sample[id_col].equals(test[id_col]),
        "Every customer exists in clientes.csv": train[customer].isin(clients[customer]).all()
        and test[customer].isin(clients[customer]).all(),
    }
    print("\nStructure:")
    for description, passed in checks.items():
        print(f"  {'OK' if passed else 'ERROR'}: {description}")

    attributes = train.drop(columns=[id_col, customer, clf, reg])
    print("\nTo explore and clean:")
    print(f"  Train rows with no attributes: {int(attributes.isna().all(axis=1).sum())}")
    print(f"  Returning customers with missing future spend: {int((train[clf].eq(1) & train[reg].isna()).sum())}")
    print(f"  Observed future spend values: {int(train[reg].notna().sum())}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
