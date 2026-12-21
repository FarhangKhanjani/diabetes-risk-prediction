"""Explain the final model with SHAP.

For logistic regression, a feature's SHAP value for one patient is
    weight * (patient's scaled value - average scaled value),
in log-odds units: how much that measurement pushes this patient's risk
score up or down compared with an average patient.

Uses the final model recorded by src.threshold. Run from the repository root:
    python -m src.explain
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.compare_models import make_models
from src.preprocessing import SEED, load_data, split_data
from src.threshold import OUT_DIR


def mean_abs_shap(explainer, X):
    values = explainer(X).values
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)


def main():
    final = json.loads((OUT_DIR / "threshold_results.json").read_text())["final_model"]
    if final != "Logistic Regression":
        raise SystemExit(f"This script explains logistic regression; final model is {final}.")

    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y)
    pipe = make_models()[final].fit(X_train, y_train)
    prep, model = pipe[:-1], pipe[-1]
    Xt_train, Xt_test = prep.transform(X_train), prep.transform(X_test)

    explainer = shap.LinearExplainer(model, shap.maskers.Independent(Xt_train, max_samples=len(Xt_train)))
    imp_test = mean_abs_shap(explainer, Xt_test)
    imp_train = mean_abs_shap(explainer, Xt_train)
    weights = pd.Series(model.coef_[0], index=Xt_train.columns)

    np.random.seed(SEED)  # beeswarm shuffles dot order randomly; fix it for a reproducible chart
    shap.plots.beeswarm(explainer(Xt_test), show=False, max_display=8)
    plt.title("SHAP values, final logistic regression (test set)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figures" / "shap_summary.png", dpi=150)
    plt.close()

    table = pd.DataFrame({
        "mean_abs_shap_test": imp_test.round(3),
        "mean_abs_shap_train": imp_train.round(3),
        "weight_scaled": weights.round(3),
    }).loc[imp_test.index]
    (OUT_DIR / "shap_importance.json").write_text(table.to_json(orient="index", indent=2))
    print(f"Final model: {final}\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
