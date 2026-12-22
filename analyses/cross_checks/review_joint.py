from common6 import *
from collections import defaultdict
import gzip
from scipy.special import gammaln

B = 9999
res = []
contrasts = []


def test(f, paths):
    prior = set().union(*(paths[i] for i in D[D.year < 2018].id if i in paths))
    for label in ["all", "dtol", "remaining", "noLep"]:
        h = pool[pool.id.isin(paths)].copy()
        if label == "noLep":
            h = h[h.order != 7088]
        h = h.reset_index(drop=True)
        y = (
            h.dtol if label == "dtol" else (h.chrday.eq(True) if label == "chrom" else h.release)
        ).values.astype(bool)
        if label == "remaining":
            y = h.release.eq(1).values & ~h.dtol.values
        if label in ["all", "noLep"]:
            for strat in [["family"], ["family", "year"]]:
                g = h[h.release.eq(1)].copy()
                obs_diff = g[g.dtol].occ.mean() - g[~g.dtol].occ.mean()
                nd = g.dtol.sum()
                nr = len(g) - nd
                perm = np.zeros(B)
                rgen = np.random.default_rng(801)
                m = 0
                mc = 0
                mr = 0
                for _, d in g.groupby(strat):
                    k = d.dtol.sum()
                    v = d.occ.to_numpy()
                    if k and k < len(d):
                        m += 1
                        mc += k
                        mr += len(d) - k
                        perm += v[
                            np.argpartition(rgen.random((B, len(d))), k - 1, axis=1)[:, :k]
                        ].sum(axis=1)
                    elif k:
                        perm += v.sum()
                stats = perm / nd - (g.occ.sum() - perm) / nr
                p2 = min(1, 2 * (1 + min(sum(stats >= obs_diff), sum(stats <= obs_diff))) / (B + 1))
                contrasts.append(
                    [
                        f,
                        label,
                        "+".join(strat),
                        nd,
                        nr,
                        m,
                        mc,
                        mr,
                        100 * obs_diff,
                        100 * stats.mean(),
                        100 * (obs_diff - stats.mean()),
                        100 * np.quantile(stats, 0.025),
                        100 * np.quantile(stats, 0.975),
                        p2,
                    ]
                )
        edges = [set(paths[i]) - prior for i in h.id]
        codes = {v: j + 1 for j, v in enumerate(sorted(set.union(*edges)))}
        mat = np.zeros((len(h), max(map(len, edges))), dtype=np.int32)
        for j, p in enumerate(edges):
            mat[j, : len(p)] = [codes[k] for k in p]

        def score(ids):
            return np.count_nonzero(np.bincount(mat[ids].ravel())[1:])

        obs = score(y)
        for mode in ["family"]:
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
            exp = sum(d.occ.mean() * y[d.index].sum() for _, d in h.groupby("family")) / y.sum()
            res.append(
                [
                    f,
                    label,
                    y.sum(),
                    100 * bell,
                    100 * exp,
                    100 * (bell - exp),
                    100 * np.quantile(occ, 0.025),
                    100 * np.quantile(occ, 0.975),
                    obs,
                    ex,
                    np.quantile(sim, 0.025),
                    np.quantile(sim, 0.975),
                ]
            )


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

df = pd.DataFrame(
    res,
    columns="tree group releases occupancy_pct family_expected_pct gap_pp occ025 occ975 edges expected_edges edge025 edge975".split(),
)
print(df.round(2).to_string(index=False))
df.to_csv("review_joint.csv", index=False)

cf = pd.DataFrame(
    contrasts,
    columns="tree subset strata dtol_n other_n mixed_strata mixed_dtol mixed_other observed_gap_pp null_mean_pp excess_pp null025 null975 two_sided_p".split(),
)
print(cf.round(4).to_string(index=False))
cf.to_csv("review_contrast.csv", index=False)
