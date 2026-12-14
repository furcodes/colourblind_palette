"""
Final, one-time evaluation of models/final_model.pkl on data/test/test.csv.

The test set is used ONLY here and ONLY for the final model. Model comparison and selection
happened earlier, on the training set (cross-validation, see training.py).

Outputs (docs/results, docs/figures):
    test_metrics.csv            accuracy, balanced accuracy, macro F1 + bootstrap 95% CI
    test_per_class.csv          precision / recall / F1 per class
    test_predictions.csv        every test palette with prediction + class probabilities
    permutation_importance.csv  which features the final model relies on (macro F1 drop)
    test_confusion_matrix.png, permutation_importance.png

Run from the repository root:  python src/evaluation.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             f1_score, precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # always import as src.* so saved pipelines load anywhere

from src.feature_engineering import RGB_COLS

TEST = ROOT / "data" / "test" / "test.csv"
MODELS, RESULTS, FIGURES = ROOT / "models", ROOT / "docs" / "results", ROOT / "docs" / "figures"
LABEL, SEED = "label", 42
CLASSES = ["friendly", "prota_unsafe", "deuta_unsafe", "trita_unsafe"]


def bootstrap_ci(y_true, y_pred, metric, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = [metric(y_true[i], y_pred[i])
             for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return np.percentile(stats, [2.5, 97.5])


def macro_f1(a, b):
    return f1_score(a, b, average="macro")


def main(verbose=True):
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(TEST)
    X, y = test[RGB_COLS], test[LABEL].to_numpy()
    final = joblib.load(MODELS / "final_model.pkl")
    index = pd.read_csv(MODELS / "model_index.csv")
    final_name = index.loc[index.file == "final_model.pkl", "model"].iloc[0]

    pred = final.predict(X)
    f1_lo, f1_hi = bootstrap_ci(y, pred, macro_f1)
    acc_lo, acc_hi = bootstrap_ci(y, pred, accuracy_score)
    metrics = pd.DataFrame([{
        "model": final_name, "n_test": len(y),
        "accuracy": accuracy_score(y, pred), "accuracy_ci95_low": acc_lo, "accuracy_ci95_high": acc_hi,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1_macro": macro_f1(y, pred), "f1_macro_ci95_low": f1_lo, "f1_macro_ci95_high": f1_hi,
        "chance_level": 1 / len(CLASSES),
    }])
    metrics.to_csv(RESULTS / "test_metrics.csv", index=False)

    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=CLASSES)
    per_class = pd.DataFrame({"class": CLASSES, "precision": pr, "recall": rc, "f1": f1,
                              "support": sup})
    per_class.to_csv(RESULTS / "test_per_class.csv", index=False)

    out = test[["palette_id", "c1_hex", "c2_hex", "c3_hex", "c4_hex"]].copy()
    out["true_label"], out["predicted"] = y, pred
    out["correct"] = y == pred
    for c, col in zip(final.classes_, final.predict_proba(X).T):
        out[f"proba_{c}"] = col.round(4)
    out.to_csv(RESULTS / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=CLASSES, ax=ax, cmap="Blues",
                                            xticks_rotation=30, colorbar=False)
    ax.grid(False)
    ax.set_title(f"Final model ({final_name}) - test set\nmacro F1 = {macro_f1(y, pred):.3f}")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_confusion_matrix.png", dpi=120)
    plt.close(fig)

    # permutation importance on the features the final model actually receives
    Xt = final[:-1].transform(X)
    names = final.named_steps["features"].get_feature_names_out()
    pi = permutation_importance(final[-1], Xt, y, scoring="f1_macro", n_repeats=10,
                                random_state=SEED, n_jobs=2)
    imp = pd.DataFrame({"feature": names, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}).sort_values("importance_mean",
                                                                           ascending=False)
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.feature, top.importance_mean, xerr=top.importance_std, color="#4C72B0")
    ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
    ax.set_title(f"Permutation importance - {final_name} (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES / "permutation_importance.png", dpi=120)
    plt.close(fig)

    if verbose:
        print(metrics.round(3).T.to_string(header=False))
        print("\nPer class:\n" + per_class.round(3).to_string(index=False))
    return metrics, per_class, imp


if __name__ == "__main__":
    main()
