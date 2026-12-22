from common6 import *
from collections import defaultdict
import gzip
from scipy.special import gammaln

B = 9999
res = []


def test(f, paths):
    prior = set().union(*(paths[i] for i in D[D.year < 2018].id if i in paths))
    for label in ["all"]:
        h = pool[pool.id.isin(paths)].copy()
        if label == "noLep":
            h = h[h.order != 7088]
        h = h.reset_index(drop=True)
        y = (
            h.dtol if label == "dtol" else (h.chrday.eq(True) if label == "chrom" else h.release)
        ).values.astype(bool)
        edges = [set(paths[i]) - prior for i in h.id]
        codes = {v: j + 1 for j, v in enumerate(sorted(set.union(*edges)))}
        mat = np.zeros((len(h), max(map(len, edges))), dtype=np.int32)
        for j, p in enumerate(edges):
            mat[j, : len(p)] = [codes[k] for k in p]

        def score(ids):
            return np.count_nonzero(np.bincount(mat[ids].ravel())[1:])

        obs = score(y)
        for mode in ["total", "family", "genus"] if label == "all" else ["family", "family4"]:
            rng = np.random.default_rng(415)
            groups = h.family
            if mode == "total":
                groups = 0 * h.family
            if mode == "occ4":
                groups = h.q4
            if mode == "genus":
                groups = h.genus
            if mode.startswith("family") and mode != "family":
                groups = 20 * h.family + h["q" + mode[6:]]
            samples = []
            free = 0
            miss = np.ones(len(codes) + 1)
            for _, ind in h.groupby(groups).groups.items():
                idx = ind.values
                n = len(idx)
                k = y[idx].sum()
                if not k:
                    continue
                if k == n:
                    samples.append(np.broadcast_to(idx, (B, n)))
                else:
                    free += k
                    samples.append(idx[np.argpartition(rng.random((B, n)), k - 1, axis=1)[:, :k]])
                v, c = np.unique(mat[idx], return_counts=True)
                v = v[v > 0]
                c = c[-len(v) :] if len(v) else np.array([])
                miss[v] *= np.exp(
                    gammaln(n - c + 1)
                    - gammaln(n - c - k + 1)
                    - gammaln(n + 1)
                    + gammaln(n - k + 1)
                )
            ex = sum(1 - miss[1:])
            sel = np.hstack(samples)
            sim = np.array([score(idx) for idx in sel])
            assert abs(sim.mean() - ex) < max(0.02, 6 * sim.std() / np.sqrt(B))
            occ = h.occ.values[sel].mean(axis=1)
            from scipy.stats import spearmanr

            slope = np.polyfit(occ, sim, 1)[0]
            corr = spearmanr(occ, sim).statistic
            bell = h.occ.values[y].mean()
            res.append(
                [
                    f,
                    mode,
                    obs,
                    ex,
                    bell,
                    occ.mean(),
                    occ.std(),
                    np.quantile(occ, 0.025),
                    np.quantile(occ, 0.975),
                    (1 + sum(occ >= bell)) / (1 + B),
                    corr,
                    0.01 * slope,
                ]
            )
            pd.DataFrame(dict(occupancy=occ, edges=sim)).to_csv(
                f + "_" + mode + ".csv.gz", index=False
            )
        pd.DataFrame(
            res,
            columns="tree constraint obs expected occObs occMean occSD occLow occHigh upperTail rho edges_per_point".split(),
        ).to_csv("joint.csv", index=False)


pool = x.copy()
for k in (2, 4, 10):
    pool["q" + str(k)] = np.ceil(pool.occ.round(9).rank(pct=True) * k).astype(int)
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
    test(f, paths)
