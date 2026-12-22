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


# Only remove DToL species through the end of each block. Keep negatives in earlier blocks.
import design

removed = d.cat.eq("dtol") & d.cl.eq(50557) & d.year.between(2018, 2025)
print(removed.sum())
assert removed.sum() == 1261


def rolling_get(t):
    design.d = d[~(removed & d.year.le(t + 1))].copy()
    return get(t)


out = []
for t in [2024, 2020, 2022]:
    tr = pd.concat([rolling_get(i) for i in range(2018, t, 2)], ignore_index=True)
    te = rolling_get(t)
    assert not pd.concat([tr, te]).query("y==1").cat.eq("dtol").any()
    for k in ["LR", "XGB", "Cat", "RF"]:
        pred = [
            alg(k, 2026).fit(tr[cols], tr.y).predict_proba(te[cols])[:, 1]
            for cols in [base, base + N]
        ]
        b, a = [ap(te.y, s) for s in pred]
        z = te.copy()
        z["base"] = pred[0]
        z["full"] = pred[1]
        lo, hi = boot(z)
        out.append([t, k, len(tr), tr.y.sum(), len(te), te.y.sum(), b, a, a - b, lo, hi])
        pd.DataFrame(
            out, columns="start method train train_events test events base full delta lo hi".split()
        ).to_csv("rolling_noD.csv", index=False)
        print(out[-1], flush=True)
