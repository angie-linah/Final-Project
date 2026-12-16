"""
Phase 2 extension: ONLINE LEARNING (2 scope points).

Simulation: the training set is split into a "base" chunk (data we have at the start) and
several "new" chunks that arrive over time. After each arrival we measure performance on the
SAME fixed test set.

Three strategies are compared:
  static  : train once on the base chunk, never update          (lower reference)
  online  : update the existing model with ONLY the new chunk    (SGD partial_fit)
  batch   : retrain from scratch on ALL data seen so far         (upper reference, costs more)

Results are averaged over several random chunk orderings to reduce noise (small dataset).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedShuffleSplit

from common import get_split

BASE_FRAC = 0.30     # share of the training data available at the start
N_CHUNKS = 7         # the remaining data arrives in this many equal chunks
N_ORDERINGS = 20     # repeat with different random orderings and average
PASSES = 10          # passes over each chunk per update


def new_model(seed, y_ref):
    """y_ref = labels of the BASE chunk only: class weights are estimated from data we already have
    (partial_fit does not accept class_weight='balanced', so we compute the weights ourselves)."""
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_ref)
    return SGDClassifier(loss="log_loss", alpha=1e-3, class_weight={0: w[0], 1: w[1]}, random_state=seed)


def fit_online(model, X, y, passes=PASSES):
    """Update (not reset) the model with this data. partial_fit keeps previous weights."""
    for _ in range(passes):
        model.partial_fit(X, y, classes=[0, 1])
    return model


def evaluate(model, Xte, yte):
    p = model.predict_proba(Xte)[:, 1]
    return f1_score(yte, (p >= 0.5).astype(int), zero_division=0), roc_auc_score(yte, p)


def run_once(Xtr, ytr, Xte, yte, seed):
    rng = np.random.default_rng(seed)
    # stratified base chunk so it contains both classes
    sss = StratifiedShuffleSplit(n_splits=1, train_size=BASE_FRAC, random_state=seed)
    base_idx, rest_idx = next(sss.split(Xtr, ytr))
    rest_idx = rng.permutation(rest_idx)
    chunks = np.array_split(rest_idx, N_CHUNKS)

    static = fit_online(new_model(seed, ytr[base_idx]), Xtr[base_idx], ytr[base_idx])
    online = fit_online(new_model(seed, ytr[base_idx]), Xtr[base_idx], ytr[base_idx])

    rows = []
    seen = list(base_idx)
    f, a = evaluate(static, Xte, yte); fo, ao = evaluate(online, Xte, yte)
    batch = fit_online(new_model(seed, ytr[base_idx]), Xtr[seen], ytr[seen])
    fb, ab = evaluate(batch, Xte, yte)
    rows.append((len(seen), f, a, fo, ao, fb, ab))

    for ch in chunks:
        seen += list(ch)
        online = fit_online(online, Xtr[ch], ytr[ch])                   # update with new chunk only
        batch = fit_online(new_model(seed, ytr[base_idx]), Xtr[seen], ytr[seen])       # retrain from scratch on everything
        f, a = evaluate(static, Xte, yte)
        fo, ao = evaluate(online, Xte, yte)
        fb, ab = evaluate(batch, Xte, yte)
        rows.append((len(seen), f, a, fo, ao, fb, ab))
    return rows


def main():
    Xtr, Xte, ytr, yte, _ = get_split()
    cols = ["n_seen", "static_F1", "static_AUC", "online_F1", "online_AUC", "batch_F1", "batch_AUC"]
    runs = [pd.DataFrame(run_once(Xtr, ytr, Xte, yte, s), columns=cols) for s in range(N_ORDERINGS)]
    mean = pd.concat(runs).groupby("n_seen").mean().round(3)
    std = pd.concat(runs).groupby("n_seen").std().round(3)

    print(f"train={len(Xtr)}  base={int(BASE_FRAC*len(Xtr))}  chunks={N_CHUNKS}  orderings={N_ORDERINGS}\n")
    print("Mean over orderings:")
    print(mean.to_string())
    last = mean.iloc[-1]
    first = mean.iloc[0]
    print("\nSummary (first row = base only, last row = all data):")
    print(f"  online  F1 {first.online_F1:.3f} -> {last.online_F1:.3f}   AUC {first.online_AUC:.3f} -> {last.online_AUC:.3f}")
    print(f"  static  F1 {last.static_F1:.3f}  AUC {last.static_AUC:.3f}  (never updated)")
    print(f"  batch   F1 {last.batch_F1:.3f}  AUC {last.batch_AUC:.3f}  (full retrain)")

    mean.to_csv("online_learning_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m, title in [(axes[0], "F1", "F1 on fixed test set"), (axes[1], "AUC", "ROC-AUC on fixed test set")]:
        for s, label in [("static", "Static (base only)"), ("online", "Online (partial_fit)"), ("batch", "Batch retrain")]:
            ax.errorbar(mean.index, mean[f"{s}_{m}"], yerr=std[f"{s}_{m}"], label=label, marker="o", capsize=2)
        ax.set_xlabel("Training examples seen"); ax.set_ylabel(m); ax.set_title(title); ax.grid(alpha=.3)
    axes[0].legend()
    plt.tight_layout(); plt.savefig("online_learning.png", dpi=150)
    print("\nSaved online_learning.png and online_learning_results.csv")


if __name__ == "__main__":
    main()
