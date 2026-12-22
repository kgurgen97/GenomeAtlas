from design import *

g = d.set_index("id")
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]
base = histcols + ["synonyms", "alt", "common", "pub"]


def get(t):
    return at(t).query("cl==50557").join(g[N + ["cat"]], on="id")


def boot(z):
    y = z.y.to_numpy()
    f, n = pd.factorize(z.family)
    n = len(n)
    # multiplicities for the same family draw in both models
    w = np.random.default_rng(18).multinomial(n, np.ones(n) / n, size=2000)

    def one(s):
        ix = np.argsort(-s)
        yy = y[ix]
        ff = f[ix]
        ends = np.r_[np.where(np.diff(s[ix]) != 0)[0], len(y) - 1]
        last = ends[np.searchsorted(ends, np.where(yy)[0])]

        def calc(a):
            b = a[ff]
            p = (b * yy).cumsum()[last]
            q = b.cumsum()[last]
            return ((p / q.clip(1)) * b[yy == 1]).sum() / max(1, p[-1])

        assert np.isclose(calc(np.ones(n)), ap(y, s))
        return np.array([calc(a) for a in w])

    return np.percentile(one(z.full.values) - one(z.base.values), [2.5, 97.5])


out = []
for t in [2024, 2020, 2022]:
    tr = pd.concat([get(k) for k in range(2018, t, 2)], ignore_index=True)
    te = get(t)
    for k, cols in [("base", base), ("full", base + N)]:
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
    te[["id", "base", "full", "y"]].to_csv(f"scores{t}.csv.gz", index=False)
    for subset, z in [("all", te), ("omit_DToL", te[~(te.y.eq(1) & te.cat.eq("dtol"))])]:
        b = ap(z.y, z.base)
        a = ap(z.y, z.full)
        row = [t, subset, len(z), z.y.sum(), b, a, a - b, *boot(z)]
        print(row, flush=True)
        out.append(row)
        pd.DataFrame(
            out, columns="start sample n events base full delta lo hi".split()
        ).sort_values(["start", "sample"]).to_csv("rolling.csv", index=False)
