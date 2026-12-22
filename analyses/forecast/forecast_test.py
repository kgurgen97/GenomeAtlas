from design import *
from sklearn.metrics import precision_recall_curve

g = d.set_index("id")
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]


def get(t):
    return at(t).join(g[N], on="id")


tr = pd.concat([get(t) for t in [2018, 2020, 2022]], ignore_index=True).query("cl==50557")
te = get(2024)
te["category"] = te.id.map(g.cat)
base = histcols + ["synonyms", "alt", "common", "pub"]
for k, cols in [("base", base), ("full", base + N), ("history_occ", histcols + N)]:
    m = CatBoostClassifier(
        depth=5,
        iterations=140,
        learning_rate=0.05,
        l2_leaf_reg=4,
        random_seed=2026,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    te[k] = m.fit(tr[cols], tr.y).predict_proba(te[cols])[:, 1]


def take(s, f):
    k = int(np.ceil(f * len(s)))
    q = np.sort(s)[-k]
    return (s > q).astype(float) + (s == q) * (k - (s > q).sum()) / (s == q).sum()


rows = []
bt = []
rec = []
for cl, z in te.groupby("cl"):
    y = z.y.to_numpy()
    group = pd.factorize(z.family)[0]
    ng = group.max() + 1
    w = np.random.default_rng(18).multinomial(ng, np.ones(ng) / ng, size=2000)

    def bstrap(s):
        ix = np.argsort(-s)
        labels = y[ix]
        fam = group[ix]
        end = np.r_[np.where(np.diff(s[ix]) != 0)[0], len(y) - 1]

        def weighted(a):
            n = a.cumsum()[end]
            h = (a * labels).cumsum()[end]
            return (np.diff(h, prepend=0) * h / np.maximum(1, n)).sum() / max(1, h[-1])

        assert np.isclose(weighted(np.ones(len(y))), ap(y, s))
        return np.array([weighted(a[fam]) for a in w])

    for k in ["base", "full", "history_occ", "pub", "nat"]:
        s = z[k].to_numpy()
        top = take(s, 0.05)
        rows.append(
            [cl, k, len(y), y.sum(), ap(y, s), auc(y, s), top @ y / y.sum(), top @ y, top.sum()]
        )
        if k not in ["base", "full"]:
            continue
        if k == "base":
            b = bstrap(s)
        else:
            diff = bstrap(s) - b
            bt.append([cl, ap(y, s) - ap(y, z.base), *np.percentile(diff, [2.5, 97.5])])
        for cat in ["all", "dtol", "erga", "otherprog", "outside"]:
            yy = y if cat == "all" else y * z.category.eq(cat).to_numpy()
            if yy.sum() == 0:
                continue
            for j in range(1, 21):
                rec.append([cl, k, cat, j, yy.sum(), take(s, j / 100) @ yy])
for name, c, r in [
    ("performance", "cl model n cases ap auc recall5 found selected", rows),
    ("bootstrap", "cl delta lo hi", bt),
    ("retrieval", "cl model category pct cases hits", rec),
]:
    df = pd.DataFrame(r, columns=c.split())
    df.to_csv(name + ".csv", index=False)
    print(df if name != "retrieval" else df.query("pct==5 and cl==50557"))
