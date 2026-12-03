"""Predicts one new purchase. Run with: python client.py examples/returning_customer.json (after train.py)

The file holds the purchase as in test.csv (column: value). For a new customer only the current
purchase is needed: the history columns can be left out.
"""

import argparse
import json

import joblib
import pandas as pd

from predict import predict
from src.data import PROJECT_ROOT, load_config, load_data
from src.preprocessing import prepare_dataset, split_features_target


# in train and test, a first purchase has 0 in these columns (the means and gaps stay empty)
FIRST_PURCHASE = {col: 0 for col in [
    "customer_tenure_days", "prior_purchase_count", "prior_total_spend",
    "purchase_count_30d", "spend_30d", "purchase_count_90d", "spend_90d",
    "purchase_count_180d", "spend_180d", "purchase_count_365d", "spend_365d"]}


def purchase_frame(purchase: dict, columns: list) -> pd.DataFrame:
    """One-row table with the columns of test.csv; anything not given is missing."""
    purchase = dict(purchase)
    if not purchase.get("prior_purchase_count"):
        # new customer: filled the way the data records first purchases
        purchase = {**FIRST_PURCHASE, **purchase}
    return pd.DataFrame([purchase]).reindex(columns=columns)


def main():
    parser = argparse.ArgumentParser(description="Repeat purchase and spend for one new purchase.")
    parser.add_argument("purchase_file", help="JSON file with the purchase (see examples/)")
    args = parser.parse_args()

    config = load_config()
    tables = load_data()
    with open(args.purchase_file, encoding="utf-8") as file:
        purchase = purchase_frame(json.load(file), tables["test"].columns)

    # same cleaning and features as test.csv, then the saved models (no retraining)
    row = prepare_dataset(purchase, tables["clientes"], config, is_train=False)
    X, _, _ = split_features_target(row, config)
    models = joblib.load(PROJECT_ROOT / config["deployment"]["model_file"])
    result = predict(models, X).iloc[0]

    kind = "new customer" if row["is_first_purchase"].iloc[0] else "returning customer"
    print(f"\nCustomer type: {kind}")
    print(f"Probability of buying again within 90 days: {result['probability']:.1%}")
    print(f"Decision (threshold {models['threshold']:.3f}): {'will return' if result['will_return'] else 'will not return'}")
    if result["will_return"]:
        print(f"Expected spend in the next 90 days: {result['spend']:,.2f} EUR")


if __name__ == "__main__":
    main()