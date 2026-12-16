"""Shared helpers for Phase 2 so every experiment uses the SAME data and split."""
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from student_project.student_project import load_data, preprocess_data  # noqa: E402

FULL_DATA = os.path.join(ROOT, "datasets", "student-mat.csv")  # Phase 2 must use the FULL data


def get_split(test_size=0.3, random_state=42):
    """Return X_train, X_test, y_train, y_test (numpy), plus feature names. Stratified, fixed seed."""
    proc = preprocess_data(load_data(FULL_DATA))
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"].values
    Xtr, Xte, ytr, yte = train_test_split(
        X.values, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return Xtr, Xte, ytr, yte, list(X.columns)


def score(y_true, y_pred, y_score=None):
    """F1 (and ROC-AUC if probabilities/scores are given)."""
    out = {"F1": round(f1_score(y_true, y_pred, zero_division=0), 3)}
    if y_score is not None:
        out["AUC"] = round(roc_auc_score(y_true, y_score), 3)
    return out
