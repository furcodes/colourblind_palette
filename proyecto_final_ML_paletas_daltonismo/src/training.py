"""
data/processed/palettes_processed.csv -> data/train/train.csv, data/test/test.csv
                                       -> models/trained_model_1..6.pkl, models/final_model.pkl
                                       -> docs/results/cv_*.csv, docs/figures/cv_confusion_matrices.png

Supervised models (5) are Pipelines:  PaletteFeaturizer -> (scaler) -> estimator
Unsupervised model: PCA (PaletteFeaturizer -> scaler -> PCA), fitted without labels
GridSearchCV (5-fold stratified, scoring = macro F1) tunes the estimator AND chooses the
feature set ("lab", "engineered", "all"), so the feature-set comparison is part of the search.

Model selection uses the TRAINING set only (CV scores, out-of-fold predictions, McNemar).
The test set is left untouched here; evaluation.py uses it once, on the final model.

Run from the repository root:  python src/training.py
"""

import time
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # always import as src.* so saved pipelines load anywhere

from src.feature_engineering import RGB_COLS, PaletteFeaturizer

PROCESSED = ROOT / "data" / "processed" / "palettes_processed.csv"
TRAIN, TEST = ROOT / "data" / "train" / "train.csv", ROOT / "data" / "test" / "test.csv"
MODELS, RESULTS, FIGURES = ROOT / "models", ROOT / "docs" / "results", ROOT / "docs" / "figures"
LABEL, SEED, TEST_SIZE = "label", 42, 0.2
CLASSES = ["friendly", "prota_unsafe", "deuta_unsafe", "trita_unsafe"]
FEATURE_SETS = ["lab", "engineered", "all"]


def model_grid():
    """(id, name, type, pipeline, param_grid)"""
    feat = ("features", PaletteFeaturizer())
    fs = {"features__feature_set": FEATURE_SETS}
    return [
        (1, "logistic_regression", "supervised",
         Pipeline([feat, ("scaler", StandardScaler()),
                   ("model", LogisticRegression(max_iter=5000))]),
         {**fs, "model__C": [0.1, 1, 10, 100]}),
        (2, "knn", "supervised",
         Pipeline([feat, ("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
         {**fs, "model__n_neighbors": [5, 15, 31], "model__weights": ["uniform", "distance"]}),
        (3, "svm_rbf", "supervised",
         Pipeline([feat, ("scaler", StandardScaler()),
                   ("model", CalibratedClassifierCV(SVC(random_state=SEED), ensemble=False))]),
         {**fs, "model__estimator__C": [1, 10, 100], "model__estimator__gamma": ["scale", 0.01]}),
        (4, "random_forest", "supervised",
         Pipeline([feat, ("model", RandomForestClassifier(n_estimators=300, random_state=SEED,
                                                           n_jobs=1))]),
         {**fs, "model__max_depth": [None, 15], "model__min_samples_leaf": [1, 3],
          "model__max_features": ["sqrt", 0.3]}),
        (5, "hist_gradient_boosting", "supervised",
         Pipeline([feat, ("model", HistGradientBoostingClassifier(max_iter=300, early_stopping=False,
                                                                   random_state=SEED))]),
         {**fs, "model__learning_rate": [0.05, 0.1], "model__max_depth": [None, 5]}),
    ]


def fit_pca(X, verbose=True):
    """Unsupervised model: PCA on the standardised "all" features, fitted WITHOUT labels.
    It predicts nothing; it is analysed for explained variance and what each component means."""
    pca = Pipeline([("features", PaletteFeaturizer("all")), ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=0.95, random_state=SEED))]).fit(X)
    p = pca.named_steps["pca"]
    full = PCA(random_state=SEED).fit(pca[:-1].transform(X))
    ev = pd.DataFrame({"component": range(1, len(full.explained_variance_ratio_) + 1),
                       "explained_variance_ratio": full.explained_variance_ratio_,
                       "cumulative": np.cumsum(full.explained_variance_ratio_)})
    ev.to_csv(RESULTS / "pca_explained_variance.csv", index=False)
    names = pca.named_steps["features"].get_feature_names_out()
    load = pd.DataFrame(p.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
    load.to_csv(RESULTS / "pca_loadings.csv")
    joblib.dump(pca, MODELS / "trained_model_6.pkl")
    if verbose:
        n90 = int(np.argmax(ev.cumulative >= 0.90)) + 1
        print(f"[6] pca (unsupervised)       {p.n_components_} components keep 95% of the variance "
              f"({n90} keep 90%), out of {len(names)} features")
    return pca, ev


def split(df):
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[LABEL], random_state=SEED)
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    TEST.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN, index=False)
    test.to_csv(TEST, index=False)
    return train, test


def compare_models_on_train(estimators, X, y, cv, best_name, verbose=True):
    """Model comparison WITHOUT touching the test set: out-of-fold predictions on the
    training data (each palette predicted by a model that never saw it), then an exact
    McNemar test of the best model against every other one."""
    y = np.asarray(y)
    oof = {name: cross_val_predict(est, X, y, cv=cv, n_jobs=2) for name, est in estimators.items()}
    pd.DataFrame({"true_label": y, **{f"oof_{k}": v for k, v in oof.items()}}).to_csv(
        RESULTS / "cv_oof_predictions.csv", index=False)

    rows = []
    for name, p in oof.items():
        if name == best_name:
            continue
        a_ok, b_ok = oof[best_name] == y, p == y
        only_best, only_other = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
        pval = binomtest(only_best, only_best + only_other, 0.5).pvalue
        rows.append({"compared_with": name, "best_right_other_wrong": only_best,
                     "other_right_best_wrong": only_other, "p_value": pval,
                     "significant_5pct": pval < 0.05})
    mc = pd.DataFrame(rows).sort_values("p_value")
    mc.to_csv(RESULTS / "cv_mcnemar_vs_best.csv", index=False)

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    order = sorted(oof, key=lambda k: -f1_score(y, oof[k], average="macro"))
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax, name in zip(axes.flat, order):
        ConfusionMatrixDisplay.from_predictions(y, oof[name], labels=CLASSES, ax=ax, colorbar=False,
                                                cmap="Blues", xticks_rotation=30)
        ax.grid(False)
        ax.set_title(f"{name}{'  (best)' if name == best_name else ''}\n"
                     f"out-of-fold macro F1 = {f1_score(y, oof[name], average='macro'):.3f}",
                     fontsize=11)
    fig.suptitle("Training set, 5-fold out-of-fold predictions", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "cv_confusion_matrices.png", dpi=120)
    plt.close(fig)
    if verbose:
        print("\nMcNemar (out-of-fold, training set) - best vs others:\n"
              + mc.round(4).to_string(index=False))
    return mc


def main(verbose=True):
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED)
    train, test = split(df)
    X, y = train[RGB_COLS], train[LABEL]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    summary, by_feature_set, fold_scores, best_estimators = [], [], [], {}
    for mid, name, mtype, pipe, grid in model_grid():
        t = time.time()
        gs = GridSearchCV(pipe, grid, cv=cv, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                          refit="f1_macro", n_jobs=2, return_train_score=True)
        gs.fit(X, y)
        res = pd.DataFrame(gs.cv_results_)
        res.drop(columns=[c for c in res.columns if c.startswith("split")]).to_csv(
            RESULTS / f"cv_results_{mid}_{name}.csv", index=False)
        i = gs.best_index_
        best_params = dict(gs.best_params_)
        summary.append({
            "model_id": mid, "model": name, "type": mtype,
            "feature_set": gs.best_params_["features__feature_set"],
            "cv_f1_macro_mean": res.loc[i, "mean_test_f1_macro"],
            "cv_f1_macro_std": res.loc[i, "std_test_f1_macro"],
            "cv_accuracy_mean": res.loc[i, "mean_test_accuracy"],
            "train_f1_macro_mean": res.loc[i, "mean_train_f1_macro"],
            "n_candidates": len(res), "search_seconds": round(time.time() - t, 1),
            "best_params": best_params,
        })
        fs_best = res.groupby("param_features__feature_set")["mean_test_f1_macro"].max()
        by_feature_set.append({"model": name, **fs_best.to_dict()})
        joblib.dump(gs.best_estimator_, MODELS / f"trained_model_{mid}.pkl")
        if verbose:
            print(f"[{mid}] {name:<24} CV macro F1 = {res.loc[i, 'mean_test_f1_macro']:.3f} "
                  f"± {res.loc[i, 'std_test_f1_macro']:.3f}  ({summary[-1]['search_seconds']}s)  "
                  f"{best_params}")

        fold_scores.append({"model": name, **{f"fold_{k + 1}": res.loc[i, f"split{k}_test_f1_macro"]
                                               for k in range(cv.get_n_splits())}})
        best_estimators[name] = gs.best_estimator_

    summary = pd.DataFrame(summary).sort_values("cv_f1_macro_mean", ascending=False)
    summary.to_csv(RESULTS / "cv_summary.csv", index=False)
    pd.DataFrame(by_feature_set).to_csv(RESULTS / "cv_by_feature_set.csv", index=False)
    pd.DataFrame(fold_scores).to_csv(RESULTS / "cv_fold_scores.csv", index=False)

    best = summary.iloc[0]
    compare_models_on_train(best_estimators, X, y, cv, best.model, verbose)
    final = joblib.load(MODELS / f"trained_model_{best.model_id}.pkl")
    joblib.dump(final, MODELS / "final_model.pkl")
    fit_pca(X, verbose)
    pd.DataFrame([{"file": f"trained_model_{r.model_id}.pkl", "model": r.model, "type": r.type}
                  for r in summary.sort_values("model_id").itertuples()]
                 + [{"file": "trained_model_6.pkl", "model": "pca", "type": "unsupervised"},
                    {"file": "final_model.pkl", "model": best.model, "type": "supervised (best CV)"}]
                 ).to_csv(MODELS / "model_index.csv", index=False)
    if verbose:
        print(f"\nFinal model: {best.model} (CV macro F1 {best.cv_f1_macro_mean:.3f})")
    return summary


if __name__ == "__main__":
    main()
