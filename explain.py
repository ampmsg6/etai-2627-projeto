"""
Explains the saved models with Kernel SHAP and LIME. Run with: python explain.py (after train.py)

Writes explain_report.txt and the figures to results/explain/.
Global: which features matter most to each model, on a sample of the training rows.
Individual: why some purchases of test.csv got their prediction. Nothing is chosen from them.
"""

import matplotlib

matplotlib.use("Agg")   # save the figures without opening windows
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import positive_scores
from src.explainability import Encoder, kernel_shap, lime_explainer, lime_explanation, prediction_function
from src.preprocessing import feature_columns, split_features_target


def section(title: str, content) -> str:
    """Title and table for one section of the report."""
    text = content.to_string() if hasattr(content, "to_string") else str(content)
    return f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{text}\n"


def save_figure(path):
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    config = load_config()
    settings = config["explain"]
    seed, top = settings["random_state"], settings["top_features"]
    out_dir = PROJECT_ROOT / settings["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    models = joblib.load(PROJECT_ROOT / config["deployment"]["model_file"])
    data = load_processed()
    X, _, y_reg = split_features_target(data["train"], config)
    X_test, _, _ = split_features_target(data["test"], config)
    ids = data["test"][config["eda"]["id_column"]]
    _, categorical, _ = feature_columns(X, config)

    # purchases explained one by one: the most and least likely to return, and the closest to the threshold
    probability = positive_scores(models["classifier"], X_test)
    threshold = models["threshold"]
    picks = {"most likely to return": int(np.argmax(probability)),
             "least likely to return": int(np.argmin(probability)),
             "closest to the threshold": int(np.abs(probability - threshold).argmin())}

    report = [section("Settings", f"Kernel SHAP: {settings['n_rows']} rows explained, {settings['background_rows']} "
                      f"background rows, {settings['n_samples']} coalitions per row\n"
                      f"LIME: top {top} features per purchase\nF1 threshold of the classifier: {threshold:.3f}")]

    # the regressor learned only from customers whose spend is known
    for task, name, rows in [("classification", "classifier", X), ("regression", "regressor", X[y_reg.notna()])]:
        model = models[name]
        unit = "probability of returning" if task == "classification" else "spend in euros"
        encoder = Encoder(rows, categorical, X_test)
        predict = prediction_function(model, task, encoder)
        training = encoder.encode(rows)

        # the encoding must not change what the model predicts
        original = positive_scores(model, rows) if task == "classification" else model.predict(rows)
        change = np.abs(predict(training) - original).max()

        # a feature left out takes the values of these reference rows (SHAP slide 18)
        rng = np.random.default_rng(seed)
        background = training[rng.choice(len(training), settings["background_rows"], replace=False)]

        # global: mean |SHAP| plot and bee swarm plot (SHAP slides 49-55)
        sample = rows.sample(min(settings["n_rows"], len(rows)), random_state=seed)
        values, base = kernel_shap(predict, background, encoder.encode(sample), settings["n_samples"], seed)
        colours = sample.copy()
        colours[categorical] = np.nan   # text has no high or low value, so it is drawn grey
        explanation = shap.Explanation(values, base_values=np.full(len(sample), base),
                                       data=colours.astype(float).to_numpy(), feature_names=encoder.columns)
        shap.plots.bar(explanation, max_display=15, show=False)
        plt.title(f"{task}: mean |SHAP value| ({unit})")
        save_figure(out_dir / f"{task}_shap_mean.png")
        shap.plots.beeswarm(explanation, max_display=15, show=False)
        plt.title(f"{task}: SHAP value of each purchase ({unit})")
        save_figure(out_dir / f"{task}_shap_beeswarm.png")

        importance = pd.DataFrame({"mean |SHAP|": np.abs(values).mean(axis=0),
                                   "mean SHAP": values.mean(axis=0)}, index=encoder.columns)
        importance = importance.sort_values("mean |SHAP|", ascending=False)
        report.append(section(
            f"{task.upper()}: global importance ({len(sample)} training rows, {unit})",
            f"base value (mean prediction on the background rows): {base:.3f}\n"
            f"largest change in prediction caused by the encoding: {change:.2e}\n\n"
            + importance.head(15).round(4).to_string()))

        # individual: the spend is only predicted for purchases predicted to return
        clients = {label: i for label, i in picks.items()
                   if task == "classification" or probability[i] >= threshold}
        client_rows = encoder.encode(X_test.iloc[list(clients.values())])
        client_values, _ = kernel_shap(predict, background, client_rows, settings["n_samples"], seed)
        explainer = lime_explainer(training, task, encoder, seed)

        for (label, i), row, shap_row in zip(clients.items(), client_rows, client_values):
            client_id, prediction = ids.iloc[i], float(predict(row[None, :])[0])
            tag = f"{task}_{label.replace(' ', '_')}"

            # SHAP: prediction = base value + one contribution per feature (SHAP slide 24)
            single = shap.Explanation(shap_row, base_values=base, data=row, feature_names=encoder.columns,
                                      display_data=X_test.iloc[i].to_numpy())
            shap.plots.waterfall(single, max_display=10, show=False)
            plt.title(f"ID {client_id}, {label}: {prediction:.3f} ({unit})")
            save_figure(out_dir / f"{tag}_shap.png")

            lime = lime_explanation(explainer, predict, task, row, top)
            lime.as_pyplot_figure(label=1)
            plt.title(f"ID {client_id}, {label}: LIME, top {top} features")
            save_figure(out_dir / f"{tag}_lime.png")

            shap_top = pd.Series(shap_row, index=encoder.columns).sort_values(key=abs, ascending=False).head(top)
            lime_top = [encoder.columns[j] for j, _ in next(iter(lime.as_map().values()))]
            report.append(section(
                f"{task.upper()}: ID {client_id}, {label}",
                f"prediction: {prediction:.3f} ({unit})   base value: {base:.3f}\n\n"
                f"Kernel SHAP, top {top} contributions:\n"
                + "\n".join(f"  {f} = {X_test.iloc[i][f]}: {v:+.4f}" for f, v in shap_top.items())
                + f"\n\nLIME, top {top} features (local fit R² = {lime.score:.2f}):\n"
                + "\n".join(f"  {rule}: {w:+.4f}" for rule, w in lime.as_list(label=1))
                + f"\n\nfeatures in both top {top}: {len(set(shap_top.index) & set(lime_top))} of {top}"))

    path = out_dir / "explain_report.txt"
    path.write_text("".join(report), encoding="utf-8")
    print("".join(report))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
