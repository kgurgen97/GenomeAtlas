from common import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import wasserstein_distance

p = paths("labelled_supertree")
d = z[z.id.isin(p)].copy().sort_values("id").reset_index(drop=True)
F = ["natBI", "natEU", "natRest", "pub", "common", "altname", "synonyms"]
prior = set().union(*(p[i] for i in c[c.year < 2024].id if i in p))
rows = []
for i, (tr, te) in enumerate(
    GroupShuffleSplit(n_splits=50, test_size=0.4, random_state=307).split(d, groups=d.genus)
):
    train = d.iloc[tr]
    v = d.iloc[te].reset_index(drop=True)
    assert not set(train.genus) & set(v.genus)
    v["ML"] = (
        RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.8, random_state=50 + i, n_jobs=1
        )
        .fit(train[F], train.pp)
        .predict(v[F])
    )
    old = np.where(v.year < 2024)[0]
    cand = np.where(v.year >= 2024)[0]
    k = round(0.4 * len(cand))
    pa = [p[t] - prior for t in v.id]
    G = pd.get_dummies(v.grp, dtype=float).values
    for tag, col in [("GBIF", "natBI"), ("ML", "ML")]:
        Q = pd.get_dummies(pd.qcut(v[col], 10, duplicates="drop"), dtype=float).values
        for combo in [0, 1]:
            mat = np.column_stack([Q, G]) if combo else Q
            for rep in range(4):
                rng = np.random.default_rng(119 * i + rep)
                avail = np.zeros(len(v), bool)
                avail[cand] = True
                seen = set()
                counts = mat[old].sum(0)
                target = mat.mean(0)
                s = []
                for j in range(k):
                    gain = np.array([len(q - seen) for q in pa]) if combo else 0
                    priority = mat @ ((len(old) + j + 1) * target - counts) + gain
                    priority[~avail] = -np.inf
                    u = rng.choice(np.where(np.abs(priority - priority.max()) < 1e-7)[0])
                    s.append(u)
                    avail[u] = False
                    seen.update(pa[u])
                    counts += mat[u]
                idx = np.r_[old, s]
                rare = v.pp.values <= v.pp.quantile(0.1)
                rows.append(
                    [
                        i,
                        tag,
                        combo,
                        rep,
                        k,
                        wasserstein_distance(v.pp, v.pp.values[idx]),
                        len(seen),
                        rare[idx].sum() / rare.sum(),
                        np.abs(G[idx].mean(0) - G.mean(0)).sum() / 2,
                    ]
                )
out = pd.DataFrame(rows, columns="split model combined repetition k W edges coverage TV".split())
out.to_csv(O / "holdout.csv", index=False)
for b in [0, 1]:
    t = out[out.combined == b].groupby(["model", "split"])[["W", "edges", "coverage", "TV"]].mean()
    print(b, t.groupby(level=0).mean(), (t.loc["ML"].W < t.loc["GBIF"].W).sum())
