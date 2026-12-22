from common6 import *
import gzip
from collections import defaultdict, Counter
from scipy.special import gammaln
from math import prod

rows = []
eq = []


def process(tree, paths):
    prior = set().union(*(paths[i] for i in D[D.year < 2018].id if i in paths))
    for sample, data in [("GB", x), ("world", D[D.year >= 2018])]:
        a = data[data.id.isin(paths)].copy().reset_index(drop=True)
        a["y"] = a.year.le(2025)
        factors = defaultdict(list)
        observed = defaultdict(set)
        for fam, h in a.groupby("family"):
            n = len(h)
            k = h.y.sum()
            if not k:
                continue
            counts = Counter(e for i in h.id for e in paths[i] if e not in prior)
            for e, j in counts.items():
                p = (
                    0
                    if n - j < k
                    else np.exp(
                        gammaln(n - j + 1)
                        - gammaln(n - j - k + 1)
                        - gammaln(n + 1)
                        + gammaln(n - k + 1)
                    )
                )
                factors[e].append((fam, p))
            for i in h[h.y].id:
                for e in paths[i]:
                    if e not in prior:
                        observed[e].add(fam)
        obs = len(observed)
        ex = sum(1 - prod(v for f, v in r) for r in factors.values())
        if sample == "GB":
            a["ref"] = a.groupby("family").occ.transform("mean")
            a["diff"] = 100 * (a.occ - a.ref) * a.y
            idx = []
            rng = np.random.default_rng(305)
            for fam, h in a.groupby("family"):
                k = h.y.sum()
                n = len(h)
                if not k:
                    continue
                ids = h.index.to_numpy()
                idx.append(
                    np.broadcast_to(ids, (19999, k))
                    if n == k
                    else ids[np.argpartition(rng.random((19999, n)), k - 1, axis=1)[:, :k]]
                )
            idx = np.hstack(idx)
            code = {e: i + 1 for i, e in enumerate(factors)}
            mat = np.zeros((len(a), max(map(len, paths.values()))), np.int32)
            for i, j in enumerate(a.id):
                l = [code.get(e, 0) for e in paths[j]]
                mat[i, : len(l)] = l
            sim = np.array([np.count_nonzero(np.bincount(mat[z].ravel())[1:]) for z in idx])
            assert abs(sim.mean() - ex) < 1
            for internal in [0, 1]:
                denom = ex - internal * sum(a.y)
                shift = 100 * (obs - sim) / denom
                for margin in [1, 2, 3, 5, 7.5, 10]:
                    p = max((1 + sum(shift <= -margin)) / 20000, (1 + sum(shift >= margin)) / 20000)
                    eq.append(
                        [
                            tree,
                            internal,
                            margin,
                            100 * (obs - ex) / denom,
                            *np.percentile(shift, [5, 95]),
                            p,
                        ]
                    )

        def add(level, t, h, oo, ee):
            rows.append(
                [
                    tree,
                    sample,
                    level,
                    t,
                    len(h),
                    sum(h.y),
                    oo,
                    ee,
                    100 * (oo / ee - 1),
                    h["diff"].sum() / sum(h.y) if sample == "GB" else np.nan,
                ]
            )

        add("none", 0, a, obs, ex)
        for lvl in ["order", "family"]:
            mapper = a.set_index("family", drop=False)[lvl].to_dict()
            losses = Counter()
            miss = Counter()
            for e, fs in observed.items():
                z = {mapper[f] for f in fs}
                if len(z) == 1:
                    losses[z.pop()] += 1
            for e, r in factors.items():
                pro = prod(v for f, v in r)
                if len(r) == 1:
                    miss[mapper[r[0][0]]] += 1 - pro
                else:
                    for k in {mapper[f] for f, v in r}:
                        miss[k] += prod(v for f, v in r if mapper[f] != k) - pro
            vals = a[lvl].value_counts()
            for t in vals.index if sample == "GB" or lvl == "order" else vals.index[:30]:
                add(lvl, t, a[a[lvl] != t], obs - losses[t], ex - miss[t])
            print(tree, sample, lvl, obs, ex, flush=True)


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
    process(f, paths)
l = pd.DataFrame(
    rows, columns="tree sample omitted taxid eligible releases gain expected pct occ_gap_pp".split()
)
l.to_csv("loo.csv", index=False)
print(
    l.groupby(["sample", "tree", "omitted"])
    .agg({"pct": ["min", "max", "size"], "occ_gap_pp": ["min", "max"]})
    .round(3)
)
e = pd.DataFrame(eq, columns="tree internal margin deviation lo90 hi90 p_equivalence".split())
print(e.round(4))
e.to_csv("eq.csv", index=False)
