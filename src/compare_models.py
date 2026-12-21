"""Compare models with 5-fold cross-validation on the training set only.

The test set is split off but never used here; it is kept for one final
evaluation after the model and threshold are chosen.

Run from the repository root:  python -m src.compare_models
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import SEED, build_preprocessor, load_data, split_data

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def make_models():
    return {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=200, random_state=SEED)),
        ]),
        "XGBoost": Pipeline([
            ("prep", build_preprocessor()),
            ("model", XGBClassifier(n_estimators=200, max_depth=5, random_state=SEED)),
        ]),
    }


def main():
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)  # test set deliberately unused
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "recall", "precision"]

    rows, results = [], {}
    for name, pipe in make_models().items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"Model": name}
        results[name] = {}
        for metric in scoring:
            s = scores[f"test_{metric}"]
            row[metric] = f"{s.mean():.3f} ± {s.std():.3f}"
            results[name][metric] = {"mean": round(float(s.mean()), 3), "std": round(float(s.std()), 3)}
        rows.append(row)

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "cv_comparison.json").write_text(json.dumps(results, indent=2))
    print("5-fold CV on training set (threshold 0.5 for recall/precision), mean ± std:")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
