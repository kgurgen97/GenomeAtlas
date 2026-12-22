from common6 import *
from collections import defaultdict
import gzip
from scipy.special import gammaln

B = 4999
res = []


def test(f, paths):
    h = D[D.id.isin(paths)].copy()
    seen = set().union(*(paths[i] for i in h[h.year < 2018].id))
    h = h[h.year >= 2018].copy()
    for restriction in ["full", "british_fixed", "outside"]:
        prior = seen.copy()
        a = h.copy()
        if restriction != "full":
            if restriction == "british_fixed":
                prior.update(*[paths[i] for i in a[a.id.isin(x.id) & a.year.le(2025)].id])
            a = a[~a.id.isin(x.id)]
        y = a.year.le(2025)
        observed = len(set().union(*(paths[i] for i in a[y].id)) - prior)
        miss = defaultdict(lambda: 1.0)
        from collections import Counter

        for fam, g in a.groupby("family"):
            n = len(g)
            k = g.year.le(2025).sum()
            if not k:
                continue
            c = Counter(v for i in g.id for v in paths[i] if v not in prior)
            for v, j in c.items():
                miss[v] *= np.exp(
                    gammaln(n - j + 1)
                    - gammaln(n - j - k + 1)
                    - gammaln(n + 1)
                    + gammaln(n - k + 1)
                )
        ex = sum(1 - p for p in miss.values())
        res.append([f, restriction, len(a), sum(y), observed, ex, 100 * (observed / ex - 1)])
        print(res[-1])


for f in ["grafted_solution", "labelled_supertree"]:
    paths = {}
    child = defaultdict(set)
    for l in gzip.open(f + ".gz", "rt"):
        i, *p = map(int, l.split())
        paths[i] = p
        for u, z in zip(p, p[1:]):
            child[u].add(z)
    # exclude species mapping to ancestors of other matched taxa, collapse unary nodes
    paths = {
        i: [v for v in p[1:] if len(child[v]) != 1] for i, p in paths.items() if not child[p[-1]]
    }
    root = next(iter(paths.values()))[0]
    if all(p[0] == root for p in paths.values()):
        paths = {i: p[1:] for i, p in paths.items()}
    test(f, paths)

pd.DataFrame(res, columns="tree condition eligible releases observed expected pct".split()).to_csv(
    "outside.csv", index=False
)
