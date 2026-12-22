from pathlib import Path
import pandas as pd, numpy as np, zipfile, gzip
from collections import defaultdict
from scipy.stats import norm

D = Path("data")
O = Path("results")
O.mkdir(exist_ok=True)
c = pd.read_csv(D / "cohort.csv.gz").query("cl==50557")
a = pd.read_csv(
    zipfile.ZipFile(D / "traits.zip").open("data/ecological_traits_2024.csv"),
    skiprows=1,
    encoding="latin1",
)
a.columns = a.columns.str.strip()
a["name"] = a.scientific_name.str.strip()
a = a[~a.name.duplicated(False)]
cols = a.columns[-22:-1]
x = (
    pd.read_csv(D / "traits_matched.csv")
    .merge(
        c[["id", "natBI", "natEU", "natRest", "pub", "common", "alt", "synonyms"]].rename(
            columns={"alt": "altname"}
        ),
        on="id",
        validate="1:1",
    )
    .merge(a[["name", "gb_10_km_squares_(2000-2016)", *cols]], on="name", validate="1:1")
    .rename(columns={"gb_10_km_squares_(2000-2016)": "atlas"})
)
assert len(x) == 606
h = x[cols].apply(pd.to_numeric, errors="coerce").eq(1)
x["fine"] = 0
for k in "123456":
    g = h[[j for j in cols if j.startswith(k)]]
    sub = g[[j for j in g if j[1].isalpha()]]
    x["fine"] += np.maximum(g.max(axis=1).astype(int), sub.sum(axis=1))
x["poly"] = x.specificity.eq("Polyphagous").astype(int)
z = x.dropna(subset=["specificity", "broad"]).copy()
z["grp"] = z.specificity + z.broad.astype(str)
assert len(z) == 565 and z.release.sum() == 364 and (z.fine >= z.breadth).all()


def weights(d, seed=91, n=4999, cl="genus"):
    j, u = pd.factorize(d[cl])
    k = len(u)
    return np.vstack(
        [np.ones(k), np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), n)]
    )[:, j]


def stat(v):
    return [v[0], *np.nanpercentile(v[1:], [2.5, 97.5]), np.isfinite(v[1:]).sum()]


def div(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def paths(tree):
    p = {}
    ch = defaultdict(set)
    for l in gzip.open(D / (tree + ".gz"), "rt"):
        i, *v = map(int, l.split())
        p[i] = v
        for a, b in zip(v, v[1:]):
            ch[a].add(b)
    p = {i: [k for k in v[1:] if len(ch[k]) != 1] for i, v in p.items() if not ch[v[-1]]}
    root = next(iter(p.values()))[0]
    return (
        {i: set(v[1:]) for i, v in p.items()}
        if all(v and v[0] == root for v in p.values())
        else {i: set(v) for i, v in p.items()}
    )


def regress(d, cols, y, label, cl="genus"):
    X = np.column_stack([np.ones(len(d)), d[cols].to_numpy(float)])
    Y = d[y].values
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ B
    S = pd.DataFrame(X * e[:, None]).groupby(d[cl].values).sum().values
    G = len(S)
    A = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(A @ S.T @ S @ A) * G / (G - 1) * (len(Y) - 1) / (len(Y) - len(B)))
    return [
        [label, len(d), k, v, v - 1.96 * s, v + 1.96 * s] for k, v, s in zip(cols, B[1:], se[1:])
    ]
