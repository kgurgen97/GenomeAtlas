import numpy as np, pandas as pd

m = pd.read_csv("moths.csv").dropna(subset=["specificity"])


def decompose(a):
    f = a.groupby("specificity").pp.agg(["size", "mean"])
    r = a[a.release == 1].groupby("specificity").pp.agg(["size", "mean"])
    p = f["size"] / len(a)
    q = r["size"] / r["size"].sum()
    comp = ((q - p) * (f["mean"] + r["mean"]) / 2).sum()
    within = ((q + p) * (r["mean"] - f["mean"]) / 2).sum()
    assert np.isclose(comp + within, a[a.release == 1].pp.mean() - a.pp.mean())
    return [a.pp.mean(), a[a.release == 1].pp.mean(), comp, within]


s = decompose(m)
Y = pd.get_dummies(m.specificity).values.astype(float)
g, n = pd.factorize(m.genus)
n = len(n)
w = np.random.default_rng(860).multinomial(n, np.ones(n) / n, 3999)[:, g]


def rates(w):
    count = w @ Y
    return count / count.sum(axis=1)[:, None], (w @ (Y * m.pp.values[:, None])) / count


p, f = rates(w)
q, r = rates(w * m.release.values)
b = np.array(
    [(p * f).sum(1), (q * r).sum(1), ((q - p) * (f + r) / 2).sum(1), ((p + q) * (r - f) / 2).sum(1)]
)
a = pd.DataFrame(
    dict(
        metric=["full", "released", "composition", "within"],
        point=s,
        lo=np.percentile(b, 2.5, axis=1),
        hi=np.percentile(b, 97.5, axis=1),
    )
)
a.to_csv("decomposition.csv", index=False)
print(a)
