import pandas as pd, numpy as np

D = pd.read_csv("cohort.csv.gz").query("cl==50557")
d = D[D.year >= 2018].copy()
d = d[~d.name.duplicated(False)]
g = pd.read_csv("gb_sd.csv.gz")
g = (
    g.groupby(["scheme", "name"])
    .agg(
        obs=("occ", "count"),
        ny=("year", "nunique"),
        nq=("rhat", "count"),
        quality=("rhat", "max"),
        occ=("occ", "mean"),
        sdmax=("sd", "mean"),
        sdmin=("sd", lambda x: np.linalg.norm(x) / 5),
    )
    .reset_index()
)
x = (
    d.merge(g[~g.name.duplicated(False)], on="name")
    .query("ny==5 and obs==5 and nq==5 and quality<=1.1")
    .copy()
)
x["release"] = x.year.le(2025).astype(int)
x["dtol"] = x.cat.eq("dtol")
assert len(x) == 1717 and x.release.sum() == 644
