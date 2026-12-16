"""
Online learning, take 2: two scenarios.

The first experiment (online_learning.py: 30% base, random arrival order) showed no gain, because
a linear model had already learned what it could from the base data and more random data did not help
even a full retrain. Here we test the two situations where online updating SHOULD matter:

  small_base : only 10% of the training data at the start, 10 chunks arrive (lots of room to learn)
  age_drift  : students arrive in order of AGE (youngest first). The base chunk contains only the
               youngest students; older cohorts arrive later. Older students fail more often, so a model
               that never updates is trained on a different population than it is tested on.
               The TEST set is a random sample of all ages, i.e. what we will meet in deployment.

Strategies: static (never updated), online (partial_fit on each new chunk only),
batch (retrain from scratch on everything seen so far).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit

from common import get_split
from online_learning import new_model, fit_online, evaluate

N_ORDERINGS = 20


def run_once(Xtr, ytr, Xte, yte, seed, base_frac, n_chunks, age=None):
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    if age is None:  # random arrival order (stratified base so both classes are present)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=base_frac, random_state=seed)
        base_idx, rest_idx = next(sss.split(Xtr, ytr))
        rest_idx = rng.permutation(rest_idx)
    else:            # arrival ordered by age; random tie-breaks so each seed differs a little
        order = np.lexsort((rng.random(n), age))
        n_base = int(base_frac * n)
        base_idx, rest_idx = order[:n_base], order[n_base:]
    chunks = np.array_split(rest_idx, n_chunks)

    static = fit_online(new_model(seed, ytr[base_idx]), Xtr[base_idx], ytr[base_idx])
    online = fit_online(new_model(seed, ytr[base_idx]), Xtr[base_idx], ytr[base_idx])
    seen = list(base_idx)

    def row(batch):
        fs, as_ = evaluate(static, Xte, yte)
        fo, ao = evaluate(online, Xte, yte)
        fb, ab = evaluate(batch, Xte, yte)
        return (len(seen), fs, as_, fo, ao, fb, ab)

    rows = [row(fit_online(new_model(seed, ytr[base_idx]), Xtr[seen], ytr[seen]))]
    for ch in chunks:
        seen += list(ch)
        online = fit_online(online, Xtr[ch], ytr[ch])
        batch = fit_online(new_model(seed, ytr[base_idx]), Xtr[seen], ytr[seen])
        rows.append(row(batch))
    return rows


def main():
    Xtr, Xte, ytr, yte, names = get_split()
    age = Xtr[:, names.index("age")]
    print("at_risk rate by age group in the TRAIN set:")
    print(pd.Series(ytr).groupby(pd.cut(age, [-.01, .2, .4, 1.0], labels=["young", "mid", "old"])).agg(["mean", "size"]).round(2).to_string())

    scenarios = {
        "small_base": dict(base_frac=0.10, n_chunks=10, age=None),
        "age_drift": dict(base_frac=0.30, n_chunks=7, age=age),
    }
    cols = ["n_seen", "static_F1", "static_AUC", "online_F1", "online_AUC", "batch_F1", "batch_AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for r, (name, kw) in enumerate(scenarios.items()):
        runs = [pd.DataFrame(run_once(Xtr, ytr, Xte, yte, s, **kw), columns=cols) for s in range(N_ORDERINGS)]
        allr = pd.concat(runs)
        mean, std = allr.groupby("n_seen").mean().round(3), allr.groupby("n_seen").std().round(3)
        print(f"\n=== {name} (mean over {N_ORDERINGS} orderings) ===")
        print(mean.to_string())
        mean.to_csv(f"online_{name}_results.csv")
        last = mean.iloc[-1]
        print(f"  final: online F1 {last.online_F1:.3f} AUC {last.online_AUC:.3f} | "
              f"static F1 {last.static_F1:.3f} AUC {last.static_AUC:.3f} | batch F1 {last.batch_F1:.3f} AUC {last.batch_AUC:.3f}")
        for c, m in enumerate(["F1", "AUC"]):
            ax = axes[r, c]
            for s, lab in [("static", "Static (base only)"), ("online", "Online (partial_fit)"), ("batch", "Batch retrain")]:
                ax.errorbar(mean.index, mean[f"{s}_{m}"], yerr=std[f"{s}_{m}"], label=lab, marker="o", capsize=2)
            ax.set_title(f"{name}: {m} on fixed test set"); ax.set_xlabel("Training examples seen"); ax.grid(alpha=.3)
    axes[0, 0].legend()
    plt.tight_layout(); plt.savefig("online_learning_scenarios.png", dpi=150)
    print("\nSaved online_learning_scenarios.png")


if __name__ == "__main__":
    main()
