from collections import Counter, defaultdict
from scipy.special import gammaln
import gzip, pandas as pd, numpy as np

d = pd.read_csv("cohort.csv.gz").query("cl==50557").set_index("id")
res = []


def test(f, paths, *args):
    h = d.loc[list(paths)]
    seen = set().union(*(paths[i] for i in h.index[h.year < 2018]))
    h = h[h.year >= 2018]
    for k in ["global", "order", "family", "familyUK", "genus"]:
        g = h.family if k == "family" else (h.genus if k == "genus" else 2 * h.family + h.ukall)
        if k == "global":
            g = h.family * 0
        if k == "order":
            g = h.order
        n = Counter(g)
        m = Counter(g[h.year <= 2025])
        obs = set()
        c = Counter()
        for i, t in g.items():
            if not m[t]:
                continue
            for v in paths[i]:
                if v not in seen:
                    c[v, t] += 1
                    if h.at[i, "year"] <= 2025:
                        obs.add(v)
        prob = defaultdict(lambda: 1.0)
        for (v, t), j in c.items():
            a = n[t]
            b = m[t]
            prob[v] *= (
                0
                if a - j < b
                else np.exp(
                    gammaln(a - j + 1)
                    - gammaln(a - j - b + 1)
                    - gammaln(a + 1)
                    + gammaln(a - b + 1)
                )
            )
        ex = sum(1 - p for p in prob.values())
        if k == "genus":
            rng = np.random.default_rng(418)
            runs = [set() for _ in range(1999)]
            movable = 0
            for t, ids in g.groupby(g):
                b = m[t]
                if not b:
                    continue
                sets = [set(paths[i]) - seen for i in ids.index]
                if len(sets) == b:
                    z = set.union(*sets)
                    for a in runs:
                        a.update(z)
                else:
                    movable += b
                    for a, ii in zip(
                        runs,
                        np.argpartition(rng.random((len(runs), len(sets))), b - 1, axis=1)[:, :b],
                    ):
                        for j in ii:
                            a.update(sets[j])
            sim = np.array(list(map(len, runs)))
            print("movable", movable, "sim", sim.mean(), np.percentile(sim, [2.5, 97.5]))
        res.append(
            [
                f,
                k,
                len(obs),
                ex,
                100 * (len(obs) / ex - 1),
                sum(b for t, b in m.items() if b < n[t]),
            ]
        )
        print(f, k, len(obs), round(ex, 2), round(100 * (len(obs) / ex - 1), 2))


for f in ["grafted_solution", "labelled_supertree"]:
    paths = {}
    child = defaultdict(set)
    for l in gzip.open(f + ".gz", "rt"):
        i, *p = map(int, l.split())
        paths[i] = p
        for x, z in zip(p, p[1:]):
            child[x].add(z)
    # exclude species mapping to ancestors of other matched taxa, collapse unary nodes
    paths = {
        i: [v for v in p[1:] if len(child[v]) != 1] for i, p in paths.items() if not child[p[-1]]
    }
    root = next(iter(paths.values()))[0]
    if all(p[0] == root for p in paths.values()):
        paths = {i: p[1:] for i, p in paths.items()}
    test(f, paths, {}, 1999)

pd.DataFrame(res, columns="tree level obs expected pct movable".split()).to_csv(
    "decomp.csv", index=False
)
