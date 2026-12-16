"""Baseline: Phase 1 models on the FULL dataset. Every Phase 2 extension is compared to these numbers."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from common import get_split, score
from student_project.student_project import train_gb_pipeline, RandomForest

Xtr, Xte, ytr, yte, names = get_split()
print(f"train={Xtr.shape}, test={Xte.shape}, at_risk rate={ytr.mean():.2f}")

results = {}

dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
results["Dummy (always 0)"] = score(yte, dummy.predict(Xte))

gb = train_gb_pipeline(pd.DataFrame(Xtr), pd.Series(ytr))
results["Gradient Boosting"] = score(yte, gb.predict(pd.DataFrame(Xte)),
                                     gb.predict_proba(pd.DataFrame(Xte))[:, 1])

rf = RandomForest(n_estimators=25, max_depth=5, random_state=42).fit(Xtr, ytr)
results["Random Forest (scratch)"] = score(yte, rf.predict(Xte))

print(pd.DataFrame(results).T.fillna("-"))
