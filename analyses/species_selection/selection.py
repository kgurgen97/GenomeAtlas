"""Fit each family block out of sample before ranking candidate species."""

from common import *
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from scipy.stats import wasserstein_distance, spearmanr

p = paths("labelled_supertree")
d = z[z.id.isin(p)].copy().sort_values("id").reset_index(drop=True)
d["fold"] = d.family.where(d.family.isin([7100, 82593]), 0)
F = ["natBI", "natEU", "natRest", "pub", "common", "altname", "synonyms"]
d["score"] = np.nan
d["prediction"] = np.nan
for key in d.fold.unique():
    tr = d[d.fold != key]
    te = d[d.fold == key]
    # No species or families shared between train and test
    assert not set(tr.family) & set(te.family)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000)).fit(
        tr[F], tr.year.lt(2024)
    )
    d.loc[te.index, "score"] = clf.predict_proba(te[F])[:, 1]
    rf = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, max_features=0.8, random_state=51, n_jobs=1
    ).fit(tr[F], tr.pp)
    d.loc[te.index, "prediction"] = rf.predict(te[F])
d[["id", "name", "fold", "year", "score", "prediction", "pp"]].to_csv(O / "oof.csv", index=False)
prior = set().union(*(p[i] for i in c[c.year < 2024].id if i in p))
rows = []
pred = []
for key in ["pooled", 7100, 82593, 0]:
    v = (d if key == "pooled" else d[d.fold == key]).reset_index(drop=True)
    old = np.where(v.year < 2024)[0]
    cand = np.where(v.year >= 2024)[0]
    y = v.year.values[cand] <= 2025
    pred.append(
        [
            key,
            len(v),
            len(old),
            len(cand),
            y.sum(),
            y.mean(),
            average_precision_score(y, v.score.values[cand]),
            roc_auc_score(y, v.score.values[cand]),
            spearmanr(v.prediction, v.pp).statistic,
        ]
    )
    # selection uses only proxies, taxonomic tree and group membership. 2024-25 outcomes used only for evaluation
    paths0 = [p[i] - prior for i in v.id]
    blocks = {}
    for col in ["family", "grp", "prediction", "natBI"]:
        s = (
            v[col]
            if col in ["family", "grp"]
            else pd.qcut(v[col].rank(method="average"), 10, labels=False, duplicates="drop")
        )
        a = pd.get_dummies(s, dtype=float).values
        blocks[col] = (a, a.mean(0))

    def choose(method, k, rng):
        if method == "random":
            return rng.choice(cand, k, replace=False)
        if method == "ML_release":
            return cand[np.argsort(-v.score.values[cand])[:k]]
        if method == "actual":
            return cand[y]
        sel = []
        avail = set(cand)
        seen = set()
        cols = {
            "taxonomy": ["family"],
            "traits": ["grp"],
            "GBIF": ["natBI"],
            "ML_balance": ["prediction"],
            "combo": ["prediction", "grp"],
            "simple_combo": ["natBI", "grp"],
            "phylo": [],
        }[method]
        counts = {c: blocks[c][0][old].sum(0) for c in cols}
        for step in range(k):
            a = np.array(sorted(avail))
            gain = np.array([len(paths0[i] - seen) for i in a], float)
            s = np.zeros(len(a))
            for col in cols:
                A, b = blocks[col]
                s += A[a] @ ((len(old) + step + 1) * b - counts[col])
            if method == "phylo":
                s = gain
            if method in ("combo", "simple_combo"):
                s += gain
            idx = rng.choice(a[np.isclose(s, s.max())])
            avail.remove(idx)
            sel.append(idx)
            seen.update(paths0[idx])
            for col in cols:
                counts[col] += blocks[col][0][idx]
        return np.array(sel)

    pp = v.pp.values
    rare = pp <= np.quantile(pp, 0.1)
    H, b = blocks["grp"]
    rng = np.random.default_rng(188)

    def evaluate(t):
        j = np.r_[old, t].astype(int)
        return [
            pp[j].mean() - pp.mean(),
            wasserstein_distance(pp, pp[j]),
            rare[j].sum() / rare.sum(),
            np.abs(H[j].mean(0) - b).sum() / 2,
            len(set().union(*(paths0[i] for i in t))),
            y[np.isin(cand, t)].mean() if len(t) else np.nan,
        ]

    for k in sorted(set([int(y.sum()), int(round(0.2 * len(cand))), int(round(0.4 * len(cand)))])):
        for method in [
            "random",
            "ML_release",
            "taxonomy",
            "traits",
            "GBIF",
            "phylo",
            "ML_balance",
            "simple_combo",
            "combo",
            "actual",
        ]:
            if method == "actual" and k != y.sum():
                continue
            n = 500 if method == "random" else 1 if method in ["ML_release", "actual"] else 40
            vals = np.array([evaluate(choose(method, k, rng)) for _ in range(n)])
            rows.append([key, k, method, n, *vals.mean(0), *np.percentile(vals[:, 1], [2.5, 97.5])])
        pd.DataFrame(
            rows,
            columns="fold k method repeats mean_gap wasserstein bottom10_coverage trait_TV new_edges selected_release_rate W_p025 W_p975".split(),
        ).to_csv(O / "strategies.csv", index=False)
pd.DataFrame(
    pred, columns="fold n prior candidates events prevalence AP auc spearman".split()
).to_csv(O / "prediction.csv", index=False)
