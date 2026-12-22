from models import *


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
    tr = pd.concat([get(i) for i in range(2018, t, 2)], ignore_index=True)
    te = get(t)
    for k in ["LR", "XGB", "Cat", "RF"]:
        pred = [
            alg(k, 2026).fit(tr[cols], tr.y).predict_proba(te[cols])[:, 1]
            for cols in [base, base + N]
        ]
        for label, mask in [
            ("all", np.ones(len(te), bool)),
            ("omit", ~(te.y.eq(1) & te.cat.eq("dtol")).values),
        ]:
            y = te.y.values[mask]
            b, a = [ap(y, s[mask]) for s in pred]
            if label == "all":
                continue
            z = te.loc[mask].copy()
            z["base"] = pred[0][mask]
            z["full"] = pred[1][mask]
            lo, hi = boot(z)
            out.append([t, k, label, len(y), sum(y), b, a, a - b, lo, hi])
        pd.DataFrame(
            out, columns="start method subset n events base full delta lo hi".split()
        ).to_csv("omit_ci.csv", index=False)
        print(out[-1], flush=True)
