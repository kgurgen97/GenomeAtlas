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


from scipy.stats import hypergeom

te = te[te.cl == 50557].join(g[["genus", "order"]], on="id")
out = []
for m in ["base", "full"]:
    w = take(te[m].values, 0.05)
    s = te[w > 0]
    h = s[s.y == 1]
    print(m, len(s), len(h), w[(w > 0) & (w < 1)].size)
    for rank in ["genus", "family", "order"]:
        cnt = h[rank].value_counts()
        out.append(
            [
                m,
                rank,
                s[rank].nunique(),
                len(cnt),
                hypergeom.sf(0, len(h), cnt, 506).sum(),
                cnt.max(),
            ]
        )
print(out)
pd.DataFrame(
    out, columns="model rank selected_richness hit_richness rarefied_506 max_hits_one_taxon".split()
).to_csv("breadth.csv", index=False)
z = te[~te.category.eq("dtol")]
if len(z):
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

    diff = bstrap(z.full.to_numpy()) - bstrap(z.base.to_numpy())
    tab = pd.DataFrame(
        [[len(z), y.sum(), ap(y, z.base), ap(y, z.full), *np.percentile(diff, [2.5, 97.5])]],
        columns="n events base full lo hi".split(),
    )
    print(tab)
    tab.to_csv("omit_dtol.csv", index=False)
