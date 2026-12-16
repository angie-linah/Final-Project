"""
Phase 2 extension: FEATURE SELECTION (1 scope point).

Idea: keep only the k most informative columns, retrain the Phase 1 models, compare to using all columns.

Important: the selector is fit on TRAINING data only (fitting it on all data would leak test labels).
Because the test set is small (119 students), we repeat over several different train/test splits
and average, so we do not mistake noise for improvement.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

from common import get_split, FULL_DATA
from student_project.student_project import (
    load_data, preprocess_data, train_gb_pipeline, RandomForest,
)

KS = [5, 10, 15, 20, 30, "all"]
METHODS = {"f_classif": f_classif, "mutual_info": lambda X, y: mutual_info_classif(X, y, random_state=0)}
N_SPLITS = 10


def evaluate(Xtr, ytr, Xte, yte):
    gb = train_gb_pipeline(pd.DataFrame(Xtr), pd.Series(ytr))
    p = gb.predict_proba(pd.DataFrame(Xte))[:, 1]
    rf = RandomForest(n_estimators=25, max_depth=5, random_state=42).fit(Xtr, ytr)
    return {
        "GB_F1": f1_score(yte, (p >= 0.5).astype(int), zero_division=0),
        "GB_AUC": roc_auc_score(yte, p),
        "RF_F1": f1_score(yte, rf.predict(Xte), zero_division=0),
    }


def select(method, k, Xtr, ytr):
    """Return the column indices to keep (chosen from training data only)."""
    if k == "all":
        return np.arange(Xtr.shape[1])
    sel = SelectKBest(METHODS[method], k=k).fit(Xtr, ytr)
    return np.where(sel.get_support())[0]


def main():
    proc = preprocess_data(load_data(FULL_DATA))
    names = np.array(proc.drop(columns=["at_risk"]).columns)
    X = proc.drop(columns=["at_risk"]).values
    y = proc["at_risk"].values

    rows = []
    for seed in range(N_SPLITS):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        for method in METHODS:
            for k in KS:
                if k == "all" and method != "f_classif":
                    continue  # "all" does not depend on the method
                idx = select(method, k, Xtr, ytr)
                r = evaluate(Xtr[:, idx], ytr, Xte[:, idx], yte)
                rows.append({"method": "none" if k == "all" else method, "k": len(idx), **r})

    res = pd.DataFrame(rows).groupby(["method", "k"]).agg(["mean", "std"]).round(3)
    res.to_csv("feature_selection_results.csv")
    mean = pd.DataFrame(rows).groupby(["method", "k"]).mean().round(3)
    print(f"Mean over {N_SPLITS} stratified 70/30 splits (selector fit on train only)\n")
    print(mean.to_string())

    base = mean.loc[("none", X.shape[1])]
    best = mean.drop(("none", X.shape[1])).sort_values("GB_F1", ascending=False).head(3)
    print("\nBaseline (all features):", dict(base))
    print("Top 3 settings by GB F1:\n", best.to_string())

    # Which features does the fixed-seed split select (k=10)?
    Xtr, Xte, ytr, yte, _ = get_split()
    idx = select("f_classif", 10, Xtr, ytr)
    print("\nTop 10 features (f_classif, fixed split):", list(names[idx]))


if __name__ == "__main__":
    main()
