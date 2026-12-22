import pandas as pd, numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

basic = ["common", "pub", "alt", "synonyms"]
full = basic + ["uk", "ireland", "eu", "pest"]


def annual(d):
    return pd.concat(
        [d[d.year >= t].assign(start=t, event=lambda v: v.year == t) for t in range(2018, 2026)],
        ignore_index=True,
    )


rows = []
tests = []


def fit(g, label, cols):
    h = g[g.groupby(["start", "genus"]).event.transform("sum") > 0].copy()
    cl = h.cl.iloc[0]
    s = h.groupby(["start", "genus"]).ngroup().values
    y = h.event.to_numpy(float)
    x = h[cols].to_numpy(float)
    e = np.bincount(s, y)
    cnt = np.bincount(s)

    def sums(X):
        return np.stack([np.bincount(s, z) for z in X.T], axis=1)

    x -= sums(x)[s] / cnt[s, None]

    def loss(b, info=False):
        z = x @ b
        w = np.exp(np.clip(z, -200, 200))
        den = np.bincount(s, w)
        p = w / den[s]
        u = p * e[s]
        if info:
            xc = x - sums(x * p[:, None])[s]
            H = xc.T @ (xc * u[:, None])
            inf = (
                pd.DataFrame(((y - u)[:, None] * xc) @ np.linalg.pinv(H), columns=cols)
                .groupby(h.family.values)
                .sum()
            )
            return inf, np.linalg.cond(H)
        return e @ np.log(den) - y @ z, x.T @ (u - y)

    r = minimize(loss, np.zeros(len(cols)), jac=True, method="BFGS", options={"gtol": 1e-6})
    inf, cond = loss(r.x, True)
    res = {}
    for i, k in enumerate(cols):
        scale = np.log(2) if k in ["pub", "cross", "unique"] else 1
        b = r.x[i] * scale
        u = inf[k] * scale
        se = np.linalg.norm(u)
        mixed = abs(x[:, i]) > 1e-10
        ne = int(y[mixed].sum())
        nf = h.loc[mixed, "family"][y[mixed] > 0].nunique()
        ok = bool(cond < 1e7 and max(abs(r.jac)) < 1e-3 and abs(b) < 10 and ne >= 20 and nf >= 10)
        rows.append(
            [
                cl,
                label,
                k,
                *np.exp(np.clip([b, b - 1.96 * se, b + 1.96 * se], -700, 700)),
                int(e.sum()),
                ne,
                nf,
                cond,
                ok,
            ]
        )
        res[k] = (b, u, ok)
    return res


def contrast(cl, key, a, b):
    for k in a:
        v = a[k][0] - b[k][0]
        se = np.linalg.norm(a[k][1].subtract(b[k][1], fill_value=0))
        tests.append(
            [
                cl,
                key,
                k,
                *np.exp([v, v - 1.96 * se, v + 1.96 * se]),
                2 * norm.sf(abs(v) / se) if se else np.nan,
                a[k][2] and b[k][2],
            ]
        )


def save():
    table = pd.DataFrame(
        rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
    )
    table.loc[~table.reliable, ["ratio", "lo", "hi"]] = np.nan
    table.to_csv("effects.csv", index=False)
    table = pd.DataFrame(tests, columns="cl model term ratio lo hi p reliable".split())
    table.loc[~table.reliable, ["ratio", "lo", "hi", "p"]] = np.nan
    table.to_csv("tests.csv", index=False)
