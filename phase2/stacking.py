"""
Phase 2 extension: STACKING (1 scope point).

Base models: your Phase 1 Gradient Boosting, your from-scratch Random Forest, plus Logistic Regression.
Meta model: a Logistic Regression that learns how to combine the base models' probabilities.

How stacking avoids cheating: the meta model must be trained on predictions the base models made on
data they did NOT train on. So we build "out-of-fold" (OOF) predictions with K-fold cross-validation:
each training row gets a prediction from a base model that never saw that row.
Then the base models are refit on ALL training data to predict the test set.

Compared against: each base model alone, and a plain average of the three (no learning).
Averaged over several splits because the test set is small.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import FULL_DATA
from student_project.student_project import (
    load_data, preprocess_data, train_gb_pipeline, RandomForest,
)

N_SPLITS = 10
K_FOLDS = 5


# Each base model: fit(X, y) -> predict_proba-like function returning P(at_risk) per row
def fit_gb(X, y):
    m = train_gb_pipeline(pd.DataFrame(X), pd.Series(y))
    return lambda Z: m.predict_proba(pd.DataFrame(Z))[:, 1]


def fit_rf(X, y):
    rf = RandomForest(n_estimators=25, max_depth=5, random_state=42).fit(X, y)
    # Scratch RF votes 0/1, so P(at_risk) = fraction of trees voting 1
    return lambda Z: np.mean([t.predict(Z) for t in rf.trees], axis=0)


def fit_lr(X, y):
    m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


BASES = {"GB": fit_gb, "RF": fit_rf, "LR": fit_lr}


def oof_predictions(Xtr, ytr, seed):
    """Out-of-fold probabilities: column per base model, row per training example."""
    oof = np.zeros((len(Xtr), len(BASES)))
    for tr, va in StratifiedKFold(K_FOLDS, shuffle=True, random_state=seed).split(Xtr, ytr):
        for j, fit in enumerate(BASES.values()):
            oof[va, j] = fit(Xtr[tr], ytr[tr])(Xtr[va])
    return oof


def run_split(X, y, seed):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)

    # 1) meta model learns from out-of-fold predictions
    meta = LogisticRegression(class_weight="balanced").fit(oof_predictions(Xtr, ytr, seed), ytr)

    # 2) refit base models on all training data, predict the test set
    test_probs = np.column_stack([fit(Xtr, ytr)(Xte) for fit in BASES.values()])

    out = {}
    for j, name in enumerate(BASES):
        out[name] = test_probs[:, j]
    out["Average"] = test_probs.mean(axis=1)
    out["Stacked"] = meta.predict_proba(test_probs)[:, 1]

    res = {}
    for name, p in out.items():
        res[name] = (f1_score(yte, (p >= 0.5).astype(int), zero_division=0), roc_auc_score(yte, p))
    return res, meta.coef_[0]


def main():
    proc = preprocess_data(load_data(FULL_DATA))
    X = proc.drop(columns=["at_risk"]).values
    y = proc["at_risk"].values

    all_res, coefs = [], []
    for seed in range(N_SPLITS):
        r, c = run_split(X, y, seed)
        all_res.append(r)
        coefs.append(c)

    models = list(all_res[0].keys())
    table = pd.DataFrame(
        {m: {"F1_mean": np.mean([r[m][0] for r in all_res]), "F1_std": np.std([r[m][0] for r in all_res]),
             "AUC_mean": np.mean([r[m][1] for r in all_res]), "AUC_std": np.std([r[m][1] for r in all_res])}
         for m in models}
    ).T.round(3)
    print(f"Mean over {N_SPLITS} stratified 70/30 splits ({K_FOLDS}-fold OOF for the meta model)\n")
    print(table.to_string())
    print("\nMeta-model weights (GB, RF, LR), mean over splits:", np.mean(coefs, axis=0).round(2))
    table.to_csv("stacking_results.csv")


if __name__ == "__main__":
    main()
