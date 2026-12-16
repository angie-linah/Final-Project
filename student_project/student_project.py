# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        roots = [os.path.dirname(here), here, os.getcwd()]  # repo root first
        candidates = []
        for r in roots:
            candidates += [
                os.path.join(r, "student-mat-mini.csv"),
                os.path.join(r, "datasets", "student-mat-mini.csv"),
            ]
        for r in roots:
            candidates += [
                os.path.join(r, "datasets", "student-mat.csv"),
                os.path.join(r, "student-mat.csv"),
            ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(
                "Could not find 'student-mat-mini.csv' or 'student-mat.csv'. "
                "Please ensure the dataset is available in the expected locations."
            )
    elif not os.path.exists(path):
        raise FileNotFoundError(f"Provided path '{path}' does not exist.")
    with open(path, 'r', encoding='utf-8-sig') as f:
        header = f.readline()
        # Determine the correct separator based on the file name
    sep = ";" if header.count(";") > header.count(",") else ","
    
    return pd.read_csv(path, sep=sep)
  
    


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().

    """
    df = load_data()
    return {
        "mean_G3": df["G3"].mean(),
        "median_absences": df["absences"].median()
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    # 1. Target (computed before grades are dropped)
    target = (df["G3"] < 10).astype(int)

    # 2. Drop grade columns to avoid leakage
    X = df.drop(columns=["G1", "G2", "G3"], errors="ignore")

    # 3. Impute missing values: median for numeric, mode for categorical
    for col in X.columns:
        if X[col].isna().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode().iloc[0])

    # 4. One-hot encode categoricals (no object dtypes remain)
    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns
    X = pd.get_dummies(X, columns=list(cat_cols), drop_first=True, dtype=int)

    # 5. Min-max scale every feature to [0, 1]
    X = X.astype(float)
    col_min, col_max = X.min(), X.max()
    rng = (col_max - col_min).replace(0, 1)  # avoid divide-by-zero on constant columns
    X = (X - col_min) / rng

    # 6. Attach target (unscaled, exactly G3 < 10)
    X["at_risk"] = target.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    if X_train is None or y_train is None:
        df = preprocess_data(load_data())
        y_train = df["at_risk"]
        X_train = df.drop(columns=["at_risk"])

    X_train = pd.DataFrame(X_train)
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    # ---- helpers ----
    @staticmethod
    def _gini(y):
        """Gini impurity of a label array: 1 - sum(p_k^2). 0 = pure, 0.5 = worst (binary)."""
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - np.sum(p ** 2)

    @staticmethod
    def _majority(y):
        """Most common class label in y."""
        return int(np.argmax(np.bincount(y)))

    def _best_split(self, X, y):
        """
        Try every feature and every candidate threshold; return (feature, threshold)
        with the lowest weighted Gini of the two child groups, or None if no split helps.
        """
        n, n_features = X.shape
        best_score = self._gini(y)  # a split must beat "no split"
        best = None
        for j in range(n_features):
            values = np.unique(X[:, j])
            if len(values) < 2:
                continue
            # midpoints between consecutive unique values
            thresholds = (values[:-1] + values[1:]) / 2.0
            for t in thresholds:
                left = X[:, j] <= t
                n_left = left.sum()
                n_right = n - n_left
                if n_left == 0 or n_right == 0:
                    continue
                score = (n_left / n) * self._gini(y[left]) + (n_right / n) * self._gini(y[~left])
                if score < best_score:
                    best_score = score
                    best = (j, t)
        return best

    def _build(self, X, y, depth):
        """Recursively build the tree; returns a nested dict."""
        # Stop: pure node, too deep, or too few rows -> leaf with majority class
        if (
            len(np.unique(y)) == 1
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < 2
        ):
            return {"leaf": True, "value": self._majority(y)}

        split = self._best_split(X, y)
        if split is None:  # no split improves purity
            return {"leaf": True, "value": self._majority(y)}

        j, t = split
        left = X[:, j] <= t
        return {
            "leaf": False,
            "feature": j,
            "threshold": t,
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    def _predict_one(self, x):
        node = self.tree
        if node is None:
            raise RuntimeError("DecisionTree must be fit before predict")
        while not node["leaf"]:
            next_node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            if next_node is None:
                raise RuntimeError("DecisionTree contains an invalid node")
            node = next_node
        return node["value"]

    # ---- public API ----
    def fit(self, X, y):
        """Build the tree from training data and store it in self.tree."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.tree = self._build(X, y, 0)
        return self

    def predict(self, X):
        """Return one predicted label (0/1) per row of X."""
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predict")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X], dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Bagging: train each tree on a bootstrap sample (rows drawn with replacement)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        size = n if self.sample_size is None else int(self.sample_size)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=size)  # with replacement
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Majority vote across all trees (ties go to class 1 = at risk)."""
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predict")
        X = np.asarray(X, dtype=float)
        votes = np.array([t.predict(X) for t in self.trees])  # shape (n_trees, n_rows)
        return (votes.mean(axis=0) >= 0.5).astype(int)


if __name__ == "__main__":
    df = load_data()
    print("Dataset loaded successfully!")
    print(df.head())
    print("Dataset shape:", df.shape)
