"""Compare observed additions with random additions across species lists."""

import numpy as np, pandas as pd, sys
from pathlib import Path
from scipy.stats import hypergeom

p = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
o = Path(__file__).resolve().parent
u = pd.read_csv(p / "Data_S12.csv")
c = pd.read_csv(p / "data/cohort.csv.gz").query("cl==50557 and year>=2018")
g = pd.read_csv(p / "data/traits_matched.csv").merge(
    u[["name", "study", "residentGB", "atlas"]], validate="1:1"
)
a = u[u.residentGB].merge(c[["name", "year"]], validate="1:1")
F = [g[g.study], g[g.study & g.residentGB], g, g[g.residentGB], a]
assert list(map(len, F)) == [565, 560, 606, 590, 665]
rows = []
wrows = []
for v in ["pp", "atlas"]:
    for f in F:
        if v not in f:
            continue
        f = f.sort_values([v, "name"])
        y = f[v].values
        t = f.year.values
        old = t < 2024
        now = t <= 2025
        N = len(f)
        r = N - old.sum()
        k = now.sum() - old.sum()
        for q in [0.05, 0.1, 0.15, 0.2, 0.25]:
            l = y <= np.quantile(y, q)
            h = hypergeom(r, (l & ~old).sum(), k)
            base = (l & old).sum()
            obs = (l & now).sum()
            rows.append([N, v, q, l.sum(), base, obs, base + h.mean(), h.cdf(obs - base)])
        rng = np.random.default_rng(419)
        ws = []

        def W(b):
            return abs(b.cumsum(axis=-1)[..., :-1] / now.sum() - np.arange(1, N) / N) @ np.diff(y)

        for i in range(100):
            b = np.tile(old, (200, 1))
            j = np.argpartition(rng.random((200, r)), k, axis=1)[:, :k]
            b[np.arange(200)[:, None], np.flatnonzero(~old)[j]] = 1
            ws.extend(W(b))
        wrows.append(
            [
                N,
                v,
                old.sum(),
                k,
                W(now),
                np.mean(ws),
                *np.quantile(ws, [0.025, 0.975]),
                (1 + sum(ws >= W(now))) / (1 + len(ws)),
            ]
        )
for r, n, col in [
    (rows, "tail", "N metric quantile low_n old observed expected p_lower"),
    (wrows, "distances", "N metric old added observed expected low high p_upper"),
]:
    df = pd.DataFrame(r, columns=col.split())
    df.to_csv(o / (n + ".csv"), index=False)
    print(df[df["quantile"] == 0.10] if n == "tail" else df.to_string(index=False))
