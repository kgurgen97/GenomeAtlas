"""Repeat the genus holdouts after excluding datasets with local records."""

from shared import *
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import spearmanr

s = pd.read_csv(D / "facets.csv.gz").merge(pd.read_csv(D / "matches.csv")[["skey", "id"]])
# include all 606 matches when screening sources, not only tree-mapped subset
bi = s.groupby("datasetKey").bi.sum()


def tot(t):
    return (
        t.groupby("id")[["all", "bi", "europe"]]
        .sum()
        .reindex(d.id, fill_value=0)
        .reset_index(drop=True)
    )


t = tot(s[~s.datasetKey.isin(bi[bi > 0].index)])
assert t.bi.sum() == 0
base = d[["pub", "common", "altname", "synonyms"]].values
F = np.column_stack([np.log2(1 + t.europe), np.log2(1 + (t["all"] - t.europe).clip(lower=0)), base])
R = []
for i, (train, test) in enumerate(
    GroupShuffleSplit(n_splits=50, test_size=0.4, random_state=307).split(d, groups=d.genus)
):
    u = d.iloc[test].reset_index(drop=True)
    pred = (
        RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.8, random_state=50 + i, n_jobs=1
        )
        .fit(F[train], pp[train])
        .predict(F[test])
    )
    h = pd.get_dummies(u.grp, dtype=float).values
    old1 = np.where(u.year < 2024)[0]
    can = np.where(u.year >= 2024)[0]
    k = round(0.4 * len(can))
    y = u.pp.values
    rare = y <= np.quantile(y, 0.1)
    paths1 = [pa[g] for g in test]
    for label, proxy in [
        ("nonlocal_RF", pred),
        ("nonlocal_GBIF", F[test, 0]),
        ("regional_GBIF", u.natBI.values),
        ("no_proxy", None),
        ("random", None),
    ]:
        V = (
            np.column_stack(
                [h, pd.get_dummies(pd.qcut(proxy, 10, duplicates="drop"), dtype=float).values]
            )
            if proxy is not None
            else h
        )
        for r in range(4):
            rng = np.random.default_rng(119 * i + r)
            seen = set()
            selected = []
            a = np.zeros(len(u), bool)
            a[can] = True
            cnt = V[old1].sum(0)
            target = V.mean(0)
            for j in range(k):
                if label == "random":
                    pick = rng.choice(np.flatnonzero(a))
                else:
                    val = V @ ((len(old1) + j + 1) * target - cnt) + np.array(
                        [len(q - seen) for q in paths1]
                    )
                    val[~a] = -np.inf
                    pick = rng.choice(np.where(abs(val - val.max()) < 1e-7)[0])
                selected.append(pick)
                seen.update(paths1[pick])
                cnt += V[pick]
                a[pick] = False
            ids = np.r_[old1, selected]
            R.append(
                [
                    i,
                    label,
                    r,
                    spearmanr(y, pred).statistic,
                    wasserstein_distance(y, y[ids]),
                    rare[ids].sum() / rare.sum(),
                    len(seen),
                ]
            )
out = pd.DataFrame(R, columns="split model rep RF_rho W coverage edges".split())
out.to_csv(O / "repeated.csv", index=False)
print(out.groupby("model")[["RF_rho", "W", "coverage", "edges"]].mean())
print(
    (
        out.groupby(["split", "model"])
        .W.mean()
        .unstack()
        .sub(out[out.model == "nonlocal_RF"].groupby("split").W.mean(), axis=0)
        > 0
    ).sum()
)
