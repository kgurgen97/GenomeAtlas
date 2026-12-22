import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from catboost import CatBoostClassifier, Pool

d = pd.read_csv("cohort.csv.gz", float_precision="round_trip").fillna({"year": 9999})
histcols = []
for rank in ["genus", "family", "order"]:
    histcols.extend([rank + s for s in ["N", "A", "R", "P"]])


def at(year):
    x = d[["id", "cl", "family", "common", "pub", "alt", "synonyms"]].copy()
    x["y"] = d.year.between(year, year + 1).astype(int)
    for r in ["genus", "family", "order"]:
        g = d[r]
        n = g.groupby(g).transform("size")
        prev = (d.year < year).groupby(g).transform("sum")
        recent = d.year.between(year - 2, year - 1).groupby(g).transform("sum")
        x[r + "N"] = np.log(n)
        x[r + "A"] = np.log1p(prev)
        x[r + "R"] = np.log1p(recent)
        x[r + "P"] = (prev + 0.1) / (n + 10)
    return x[d.year >= year].copy()
