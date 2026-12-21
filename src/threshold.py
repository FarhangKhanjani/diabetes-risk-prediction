"""Choose a decision threshold without looking at the test set.

1. Cross-validation on the training set gives an out-of-fold probability for
   every training patient (each predicted by a model that never saw them).
2. For each model, pick the highest threshold whose out-of-fold recall is at
   least RECALL_TARGET (a higher threshold means fewer false alarms).
3. Pick the final model by out-of-fold precision at that threshold.
4. Fit the final model on the whole training set and evaluate it ONCE on the
   test set at the chosen threshold.

Run from the repository root:  python -m src.threshold
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.compare_models import make_models
from src.preprocessing import SEED, load_data, split_data

RECALL_TARGET = 0.85
CANDIDATES = ["Logistic Regression", "XGBoost"]
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def pick_threshold(y_true, probs, recall_target=RECALL_TARGET):
    """Highest threshold whose recall is still >= recall_target."""
    _, recall, thresholds = precision_recall_curve(y_true, probs)
    ok = np.where(recall[:-1] >= recall_target)[0]  # recall[i] belongs to thresholds[i]
    return float(thresholds[ok.max()])


def metrics_at(y_true, probs, threshold):
    """Confusion-matrix counts and the metrics built from them."""
    tn, fp, fn, tp = confusion_matrix(y_true, (probs >= threshold).astype(int)).ravel()
    return {
        "threshold": round(threshold, 4),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
        "recall": round(float(tp / (tp + fn)), 3),
        "precision": round(float(tp / (tp + fp)), 3),
        "specificity": round(float(tn / (tn + fp)), 3),
        "auc": round(float(roc_auc_score(y_true, probs)), 3),
    }


def plot_pr_curves(y_train, oof, chosen, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, probs in oof.items():
        precision, recall, _ = precision_recall_curve(y_train, probs)
        line, = ax.plot(recall, precision, label=name)
        m = chosen[name]
        ax.plot(m["recall"], m["precision"], "o", color=line.get_color())
    ax.axvline(RECALL_TARGET, color="grey", ls="--", lw=1, label=f"recall target {RECALL_TARGET}")
    ax.axhline(y_train.mean(), color="grey", ls=":", lw=1, label="no-skill (share diabetic)")
    ax.set_xlabel("Recall (share of diabetic patients caught)")
    ax.set_ylabel("Precision (share of flagged who are diabetic)")
    ax.set_title("Precision-recall, 5-fold CV on training set")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(m, title, path):
    """2x2 confusion matrix with counts and plain-language labels."""
    cells = [[m["TP"], m["FN"]], [m["FP"], m["TN"]]]
    labels = [["caught", "missed"], ["false alarm", "correctly cleared"]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow([[1, 0], [0, 1]], cmap="Blues", vmin=-0.5, vmax=1.6)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i][j]}\n{labels[i][j]}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["Flagged diabetic", "Not flagged"])
    ax.set_yticks([0, 1], ["Diabetic", "Not diabetic"])
    ax.set_xlabel("Model says")
    ax.set_ylabel("Truth")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = make_models()

    oof, cv_results = {}, {}
    for name in CANDIDATES:
        oof[name] = cross_val_predict(models[name], X_train, y_train, cv=cv,
                                      method="predict_proba")[:, 1]
        t = pick_threshold(y_train, oof[name])
        cv_results[name] = metrics_at(y_train, oof[name], t)

    final = max(CANDIDATES, key=lambda n: cv_results[n]["precision"])
    threshold = cv_results[final]["threshold"]

    model = models[final].fit(X_train, y_train)
    test_probs = model.predict_proba(X_test)[:, 1]
    test_result = metrics_at(y_test, test_probs, threshold)

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)
    plot_pr_curves(y_train, oof, cv_results, OUT_DIR / "figures" / "precision_recall_cv.png")
    plot_confusion(
        test_result,
        f"{final}, threshold {threshold:.3f}, test set ({len(y_test)} patients)",
        OUT_DIR / "figures" / "confusion_matrix_test.png",
    )
    results = {
        "recall_target": RECALL_TARGET,
        "cv_on_training_set": cv_results,
        "final_model": final,
        "test_set_once": test_result,
    }
    (OUT_DIR / "threshold_results.json").write_text(json.dumps(results, indent=2))

    print(f"Cross-validation on training set (threshold chosen for recall >= {RECALL_TARGET}):")
    for name, m in cv_results.items():
        print(f"  {name:20s} {m}")
    print(f"\nFinal model (chosen by CV precision): {final}, threshold {threshold:.4f}")
    print(f"Test set, evaluated once: {test_result}")


if __name__ == "__main__":
    main()
